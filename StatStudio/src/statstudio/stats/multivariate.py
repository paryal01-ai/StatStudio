from __future__ import annotations

from typing import Sequence

import numpy as np
import polars as pl
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import FactorAnalysis, PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from statstudio.stats.common import numeric_columns
from statstudio.stats.results import AnalysisResult


def _numeric_matrix(df: pl.DataFrame, columns: Sequence[str]) -> tuple[pl.DataFrame, np.ndarray]:
    columns = list(columns)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {', '.join(missing)}")
    frame = df.select(columns).with_columns(
        [pl.col(c).cast(pl.Float64, strict=False) for c in columns]
    )
    frame = frame.filter(pl.all_horizontal([pl.col(c).is_not_null() & pl.col(c).is_not_nan() for c in columns]))
    if frame.height < 3:
        raise ValueError("At least three complete rows are required.")
    return frame, frame.to_numpy()


def _confusion_frame(actual: np.ndarray, predicted: np.ndarray) -> pl.DataFrame:
    actual_values = np.unique(actual)
    predicted_values = np.unique(predicted)
    data: dict[str, list[object]] = {"Actual": actual_values.tolist()}
    for level in predicted_values:
        data[str(level)] = [
            int(np.sum((actual == value) & (predicted == level))) for value in actual_values
        ]
    return pl.DataFrame(data)


def pca(df: pl.DataFrame, columns: Sequence[str] | None = None, n_components: int = 2, standardize: bool = True) -> AnalysisResult:
    if columns is None:
        columns = numeric_columns(df)
    if not columns:
        raise ValueError("Choose at least one numeric column.")
    if int(n_components) < 1:
        raise ValueError("The number of components must be at least one.")
    frame, matrix = _numeric_matrix(df, columns)
    if standardize:
        matrix = StandardScaler().fit_transform(matrix)
    n_components = min(n_components, len(columns), len(frame))
    model = PCA(n_components=n_components)
    scores = model.fit_transform(matrix)
    eigen_scale = (len(frame) - 1) / len(frame) if standardize and len(frame) > 1 else 1.0
    eigenvalues = model.explained_variance_ * eigen_scale
    loadings = pl.DataFrame(
        {
            "Variable": list(columns),
            **{f"PC{i + 1}": model.components_.T[:, i] for i in range(n_components)},
        }
    )
    explained = pl.DataFrame(
        {
            "Component": [f"PC{i + 1}" for i in range(n_components)],
            "Eigenvalue": eigenvalues,
            "Variance Explained": model.explained_variance_ratio_,
            "Cumulative": np.cumsum(model.explained_variance_ratio_),
        }
    )
    score_frame = pl.DataFrame({f"PC{i + 1}": scores[:, i] for i in range(n_components)})
    result = AnalysisResult(
        title="Principal Component Analysis",
        analysis_type="pca",
        params={"columns": list(columns), "n_components": n_components, "standardize": standardize},
    )
    result.add_table("Explained Variance", explained)
    result.add_table("Loadings", loadings)
    result.add_table("Component Scores (first rows)", score_frame.head(50), include_in_report=False)
    result.add_plot("scree", {"eigenvalues": eigenvalues.tolist()}, title="Scree Plot")
    if n_components >= 2:
        result.add_plot(
            "pca_biplot",
            {"scores": score_frame.head(500).to_dict(as_series=False), "loadings": loadings.to_dicts()},
            title="PCA Biplot",
            data=score_frame.head(500),
        )
    result.add_plot(
        "correlation_heatmap",
        {"columns": list(columns), "matrix": loadings.to_dict(as_series=False)},
        title="Loadings Heatmap",
        data=loadings,
    )
    result.summary = (
        f"{n_components} components explain {explained['Cumulative'][-1] * 100:.1f}% "
        f"of the variance across {len(columns)} variables and {len(frame)} rows."
    )
    return result


def kmeans_clustering(
    df: pl.DataFrame,
    columns: Sequence[str] | None = None,
    n_clusters: int = 3,
    standardize: bool = True,
) -> AnalysisResult:
    if columns is None:
        columns = numeric_columns(df)
    frame, matrix = _numeric_matrix(df, columns)
    if standardize:
        matrix = StandardScaler().fit_transform(matrix)
    n_clusters = max(1, min(n_clusters, len(frame)))
    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    labels = model.fit_predict(matrix)
    score = silhouette_score(matrix, labels) if n_clusters > 1 and len(frame) > n_clusters else np.nan
    profile = frame.with_columns(pl.Series("Cluster", labels))
    means = (
        profile.group_by("Cluster")
        .agg([pl.col(column).mean().alias(column) for column in columns])
        .sort("Cluster")
    )
    counts = profile["Cluster"].value_counts().sort("Cluster").rename({"count": "N"})
    result = AnalysisResult(
        title="K-Means Clustering",
        analysis_type="kmeans",
        params={"columns": list(columns), "n_clusters": n_clusters, "standardize": standardize},
    )
    result.add_table("Cluster Sizes", counts)
    result.add_table("Cluster Means", means)
    result.add_table("Cluster Assignments", profile.head(200), include_in_report=False)
    result.add_plot(
        "cluster_scatter",
        {"x": columns[0], "y": columns[1] if len(columns) > 1 else columns[0], "group": "Cluster"},
        title="K-Means Clusters",
        data=profile,
    )
    result.summary = f"{n_clusters} clusters from {len(frame)} rows; silhouette score = {score:.3f}."
    return result


def hierarchical_clustering(
    df: pl.DataFrame,
    columns: Sequence[str] | None = None,
    n_clusters: int = 3,
    linkage_method: str = "ward",
) -> AnalysisResult:
    if columns is None:
        columns = numeric_columns(df)
    frame, matrix = _numeric_matrix(df, columns)
    matrix = StandardScaler().fit_transform(matrix)
    linkage_matrix = linkage(matrix, method=linkage_method)
    labels = fcluster(linkage_matrix, t=n_clusters, criterion="maxclust")
    profile = frame.with_columns(pl.Series("Cluster", labels - 1))
    means = (
        profile.group_by("Cluster")
        .agg([pl.col(column).mean().alias(column) for column in columns])
        .sort("Cluster")
    )
    result = AnalysisResult(
        title="Hierarchical Clustering",
        analysis_type="hierarchical_clustering",
        params={"columns": list(columns), "n_clusters": n_clusters, "linkage_method": linkage_method},
    )
    result.add_table("Cluster Means", means)
    result.add_table("Cluster Assignments", profile.head(200), include_in_report=False)
    result.add_plot(
        "dendrogram",
        {"linkage": linkage_matrix.tolist()},
        title="Dendrogram",
    )
    result.summary = f"{n_clusters} clusters using {linkage_method} linkage across {len(frame)} rows."
    return result


def discriminant_analysis(
    df: pl.DataFrame,
    response: str,
    predictors: Sequence[str],
    method: str = "lda",
    cross_validate: bool = True,
    folds: int = 5,
    priors: Sequence[float] | None = None,
) -> AnalysisResult:
    if response not in df.columns:
        raise KeyError(response)
    predictors = [p for p in predictors if p != response]
    if not predictors:
        raise ValueError("Choose at least one predictor.")
    frame = df.select(list(dict.fromkeys([response] + predictors)))
    frame = frame.with_columns([pl.col(p).cast(pl.Float64, strict=False) for p in predictors])
    frame = frame.drop_nulls().drop_nans()
    if frame[response].n_unique() < 2:
        raise ValueError("Response must contain at least two classes.")
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    method = method.lower()
    if method in {"qda", "quadratic"}:
        model = QuadraticDiscriminantAnalysis(priors=priors)
        method_label = "QDA"
    else:
        model = LinearDiscriminantAnalysis(priors=priors)
        method_label = "LDA"
    x = frame.select(predictors).to_numpy()
    y = frame[response].to_numpy()
    model.fit(x, y)
    predicted = model.predict(x)
    accuracy = float(np.mean(predicted == y))
    confusion = _confusion_frame(y, predicted)
    cv_accuracy = np.nan
    cv_confusion = None
    if cross_validate and len(frame) >= max(6, folds):
        folds = max(2, min(int(folds), int(frame[response].value_counts()["count"].min())))
        try:
            cv_predicted = cross_val_predict(model, x, y, cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=42))
            cv_accuracy = float(np.mean(cv_predicted == y))
            cv_confusion = _confusion_frame(y, cv_predicted)
        except Exception:
            cv_accuracy = np.nan
    result = AnalysisResult(
        title=f"Discriminant Analysis ({method_label}): {response}",
        analysis_type="discriminant",
        params={"response": response, "predictors": list(predictors), "method": method, "cross_validate": cross_validate, "folds": folds},
    )
    if hasattr(model, "coef_"):
        coefficient_data: dict[str, object] = {"Variable": list(predictors)}
        for index, row in enumerate(np.atleast_2d(model.coef_)):
            coefficient_data[f"Coefficient {index + 1}"] = row
        result.add_table("Discriminant Coefficients", pl.DataFrame(coefficient_data))
    result.add_table("Confusion Matrix", confusion)
    result.add_table("Accuracy", pl.DataFrame([{"Training Accuracy": accuracy, "Cross-Validated Accuracy": cv_accuracy, "N": len(frame), "Method": method_label}]))
    if cv_confusion is not None:
        result.add_table("Cross-Validated Confusion Matrix", cv_confusion)
    if hasattr(model, "priors_"):
        result.add_table("Class Priors", pl.DataFrame({"Class": model.classes_, "Prior": model.priors_}))
    result.add_model("discriminant", model)
    result.summary = f"{len(model.classes_)} classes, {method_label} accuracy = {accuracy:.3f}, CV accuracy = {cv_accuracy:.3f}, N = {len(frame)}."
    return result


def canonical_correlation(df: pl.DataFrame, x_columns: Sequence[str], y_columns: Sequence[str]) -> AnalysisResult:
    from sklearn.cross_decomposition import CCA

    x_columns = [c for c in x_columns if c in df.columns]
    y_columns = [c for c in y_columns if c in df.columns]
    if not x_columns or not y_columns:
        raise ValueError("Choose at least one variable in each set.")
    frame = df.select(list(dict.fromkeys(x_columns + y_columns)))
    frame = frame.with_columns([pl.col(column).cast(pl.Float64, strict=False) for column in frame.columns])
    frame = frame.drop_nulls().drop_nans()
    if len(frame) < 3:
        raise ValueError("At least three complete rows are required.")
    components = min(len(x_columns), len(y_columns))
    model = CCA(n_components=components)
    model.fit(frame.select(x_columns).to_numpy(), frame.select(y_columns).to_numpy())
    x_scores, y_scores = model.transform(frame.select(x_columns).to_numpy(), frame.select(y_columns).to_numpy())
    correlations = [float(np.corrcoef(x_scores[:, i], y_scores[:, i])[0, 1]) for i in range(components)]
    table = pl.DataFrame({"Canonical Variate": [f"CV{i + 1}" for i in range(components)], "Correlation": correlations})
    weights_x = pl.DataFrame(
        {
            "Variable": x_columns,
            **{f"X{i + 1}": model.x_weights_[:, i] for i in range(components)},
        }
    )
    weights_y = pl.DataFrame(
        {
            "Variable": y_columns,
            **{f"Y{i + 1}": model.y_weights_[:, i] for i in range(components)},
        }
    )
    result = AnalysisResult(title="Canonical Correlation Analysis", analysis_type="canonical_correlation", params={"x_columns": x_columns, "y_columns": y_columns, "components": components})
    result.add_table("Canonical Correlations", table)
    result.add_table("X Weights", weights_x)
    result.add_table("Y Weights", weights_y)
    result.add_model("canonical", model)
    result.summary = f"First canonical correlation = {correlations[0]:.4f}; N = {len(frame)}."
    return result


def factor_analysis(
    df: pl.DataFrame,
    columns: Sequence[str] | None = None,
    n_factors: int = 2,
    rotation: str = "varimax",
) -> AnalysisResult:
    if columns is None:
        columns = numeric_columns(df)
    frame, matrix = _numeric_matrix(df, columns)
    if len(columns) < 2:
        raise ValueError("Factor analysis requires at least two numeric variables.")
    if n_factors < 1 or n_factors >= len(columns):
        raise ValueError("The number of factors must be at least 1 and fewer than the number of variables.")
    matrix = StandardScaler().fit_transform(matrix)
    model = FactorAnalysis(n_components=n_factors, rotation=rotation, random_state=42)
    model.fit(matrix)
    loadings = pl.DataFrame(
        {
            "Variable": list(columns),
            **{f"Factor {i + 1}": model.components_.T[:, i] for i in range(n_factors)},
        }
    )
    transformed = model.transform(matrix)
    scores = pl.DataFrame(
        {f"Factor {i + 1}": transformed[:, i] for i in range(n_factors)}
    )
    result = AnalysisResult(
        title="Factor Analysis",
        analysis_type="factor_analysis",
        params={"columns": list(columns), "n_factors": n_factors, "rotation": rotation},
    )
    result.add_table("Loadings", loadings)
    result.add_table("Factor Scores (first rows)", scores.head(100), include_in_report=False)
    result.summary = f"Extracted {n_factors} factors from {len(columns)} variables ({len(frame)} rows)."
    return result


def manova(df: pl.DataFrame, responses: Sequence[str], factor: str) -> AnalysisResult:
    try:
        from statsmodels.multivariate.manova import MANOVA
    except Exception as exc:
        raise ValueError(f"MANOVA is unavailable: {exc}") from exc
    if not responses:
        raise ValueError("Choose at least one response.")
    frame = df.select(list(dict.fromkeys(list(responses) + [factor])))
    frame = frame.drop_nulls().drop_nans()
    response_terms = " + ".join(f'Q("{r}")' for r in responses)
    formula = f"{response_terms} ~ C(Q(\"{factor}\"))"
    data = {name: frame[name].to_numpy() for name in responses}
    data[factor] = frame[factor].to_list()
    try:
        model = MANOVA.from_formula(formula, data=data)
        fit = model.mv_test()
    except Exception as exc:
        raise ValueError(f"MANOVA failed: {exc}") from exc
    result = AnalysisResult(
        title="Multivariate Analysis of Variance",
        analysis_type="manova",
        params={"responses": list(responses), "factor": factor},
    )
    try:
        summary = fit.summary()
        frames = []
        for table in summary.tables:
            if not hasattr(table, "columns") or len(table.columns) < 5:
                continue
            table_frame = table.copy()
            term = str(table_frame.columns[0])
            table_frame.insert(0, "Term", term)
            table_frame = table_frame.reset_index().rename(columns={"index": "Test"})
            frames.append(pl.from_pandas(table_frame))
        if frames:
            result.add_table("MANOVA Tests", pl.concat(frames, how="diagonal_relaxed"))
        else:
            result.add_table("MANOVA Summary", pl.DataFrame([{"Summary": str(fit)}]))
    except Exception:
        result.add_table("MANOVA Summary", pl.DataFrame([{"Summary": str(fit)}]))
    result.summary = f"MANOVA for {', '.join(responses)} by {factor}; N = {len(frame)}."
    return result
