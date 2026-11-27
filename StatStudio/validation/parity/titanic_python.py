from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from statstudio.stats import correlation, distributions, hypothesis, multivariate, predictive, regression

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "titanic.csv"
OUT = ROOT / "results" / "titanic_python.json"


def number(value: Any) -> float | int | None:
    if value is None:
        return None
    if isinstance(value, (np.integer, int)):
        return int(value)
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if not math.isfinite(result) else result


def table(result, title: str) -> pd.DataFrame:
    for item in result.tables:
        if item.title == title:
            return item.frame
    raise KeyError(f"{result.title}: {title}")


def optional_table(result, title: str) -> pd.DataFrame | None:
    for item in result.tables:
        if item.title == title:
            return item.frame
    return None


def metric(frame: pd.DataFrame, label: str) -> Any:
    match = frame.loc[frame["Metric"].astype(str) == label, "Value"]
    return match.iloc[0] if len(match) else None


def row_by(frame: pd.DataFrame, column: str, value: Any) -> pd.Series:
    match = frame.loc[frame[column].astype(str) == str(value)]
    return match.iloc[0]


def add_distribution(frame: pd.DataFrame, variable: str, group: str, values: list[Any], label_prefix: str) -> dict[str, Any]:
    result = distributions.distribution_summary(frame, [variable], group=group)
    summary = table(result, "Summary Statistics")
    normal = optional_table(result, "Normality (Shapiro-Wilk)")
    out: dict[str, Any] = {}
    for value in values:
        row = row_by(summary, "Group", value)
        prefix = f"distribution.{label_prefix}_{value}"
        for key in ["N", "Missing", "Mean", "Std Dev", "Std Error", "CI Low", "CI High", "Min", "Q1", "Median", "Q3", "Max", "Skewness", "Kurtosis"]:
            out[f"{prefix}.{key}"] = number(row[key])
        if normal is not None:
            shapiro = row_by(normal, "Group", value)
            out[f"{prefix}.shapiro_W"] = number(shapiro["W"])
            out[f"{prefix}.shapiro_p"] = number(shapiro["p-value"])
    return out


def add_anova(frame: pd.DataFrame, prefix: str, response: str, factor: str, levels: list[Any]) -> dict[str, Any]:
    result = hypothesis.fit_y_by_x(frame, response, factor)
    anova = table(result, "ANOVA").iloc[0]
    means = table(result, "Group Means")
    levene = table(result, "Homogeneity of Variance").iloc[0]
    out: dict[str, Any] = {
        f"{prefix}.F": number(anova["F"]),
        f"{prefix}.p": number(anova["p-value"]),
        f"{prefix}.df_between": number(anova["df Between"]),
        f"{prefix}.df_within": number(anova["df Within"]),
        f"{prefix}.levene_F": number(levene["Statistic"]),
        f"{prefix}.levene_p": number(levene["p-value"]),
    }
    for level in levels:
        row = row_by(means, factor, level)
        out[f"{prefix}.mean_{level}"] = number(row["Mean"])
        out[f"{prefix}.sd_{level}"] = number(row["Std Dev"])
        out[f"{prefix}.n_{level}"] = number(row["N"])
    return out


def add_classification_model(name: str, result) -> dict[str, Any]:
    summary = table(result, "Model Summary")
    accuracy = number(metric(summary, "Train Accuracy"))
    out: dict[str, Any] = {
        f"ml.{name}.train_accuracy": accuracy,
        f"ml.{name}.train_error": None if accuracy is None else 1.0 - float(accuracy),
        f"ml.{name}.train_n": number(metric(summary, "Training N")),
    }
    confusion = table(result, "Confusion Matrix").set_index("Actual")
    for actual in ["0", "1"]:
        for predicted in ["0", "1"]:
            if actual in confusion.index and predicted in confusion.columns:
                out[f"ml.{name}.confusion_{actual}_{predicted}"] = number(confusion.loc[actual, predicted])
    return out


def add_simple_regression(frame: pd.DataFrame, prefix: str, response: str, predictor: str) -> dict[str, Any]:
    result = hypothesis.fit_y_by_x(frame, response, predictor)
    coefficients = table(result, "Coefficients").set_index("Term")
    metrics = table(result, "Model Metrics")
    predictor_term = f'Q("{predictor}")'
    out: dict[str, Any] = {
        f"{prefix}.intercept": number(coefficients.loc["Intercept", "Estimate"]),
        f"{prefix}.slope": number(coefficients.loc[predictor_term, "Estimate"]),
        f"{prefix}.slope_se": number(coefficients.loc[predictor_term, "Std Error"]),
        f"{prefix}.slope_ci_low": number(coefficients.loc[predictor_term, "CI Low"]),
        f"{prefix}.slope_ci_high": number(coefficients.loc[predictor_term, "CI High"]),
    }
    for label, key in [
        ("N", "N"),
        ("R-squared", "r_squared"),
        ("Adjusted R-squared", "adj_r_squared"),
        ("F statistic", "F"),
        ("Model p-value", "p"),
        ("AIC", "AIC"),
        ("BIC", "BIC"),
        ("Residual std error", "rmse"),
    ]:
        out[f"{prefix}.{key}"] = number(metric(metrics, label))
    return out


def main() -> None:
    frame = pd.read_csv(DATA)
    out: dict[str, Any] = {
        "dataset.rows": int(len(frame)),
        "dataset.age_missing": int(frame["Age"].isna().sum()),
        "dataset.embarked_missing": int(frame["Embarked"].isna().sum()),
    }

    out.update(add_distribution(frame, "Age", "Survived", [0, 1], "Age.Survived"))
    out.update(add_distribution(frame, "Fare", "Pclass", [1, 2, 3], "Fare.Pclass"))
    out.update(add_anova(frame, "anova.Fare_Pclass", "Fare", "Pclass", [1, 2, 3]))
    out.update(add_anova(frame, "anova.Age_Survived", "Age", "Survived", [0, 1]))
    out.update(add_simple_regression(frame, "fit_yx.Fare_Age", "Fare", "Age"))

    ols = regression.linear_regression(frame, "Fare", ["Age", "SibSp", "Parch", "Pclass", "Sex"], interactions=False)
    coefficients = table(ols, "Coefficients").set_index("Term")
    terms = {
        "intercept": "Intercept",
        "Age": 'Q("Age")',
        "SibSp": 'Q("SibSp")',
        "Parch": 'Q("Parch")',
        "Pclass": 'Q("Pclass")',
        "Sex_male": 'C(Q("Sex"))[T.male]',
    }
    for key, term in terms.items():
        out[f"ols.Fare.{key}"] = number(coefficients.loc[term, "Estimate"])
        out[f"ols.Fare.{key}_se"] = number(coefficients.loc[term, "Std Error"])
    metrics = table(ols, "Model Metrics")
    for label, key in [
        ("N", "N"),
        ("R-squared", "r_squared"),
        ("Adjusted R-squared", "adj_r_squared"),
        ("F statistic", "F"),
        ("Model p-value", "p"),
        ("AIC", "AIC"),
        ("BIC", "BIC"),
        ("Residual std error", "rmse"),
    ]:
        out[f"ols.Fare.{key}"] = number(metric(metrics, label))

    logit = regression.logistic_regression(frame, "Survived", ["Sex", "Pclass", "Age", "Fare"])
    coefficients = table(logit, "Coefficients").set_index("Term")
    terms = {
        "intercept": "Intercept",
        "Sex_male": 'C(Q("Sex"))[T.male]',
        "Pclass": 'Q("Pclass")',
        "Age": 'Q("Age")',
        "Fare": 'Q("Fare")',
    }
    for key, term in terms.items():
        out[f"logit.Survived.{key}"] = number(coefficients.loc[term, "Estimate"])
        out[f"logit.Survived.{key}_se"] = number(coefficients.loc[term, "Std Error"])
        out[f"logit.Survived.{key}_z"] = number(coefficients.loc[term, "z"])
        out[f"logit.Survived.{key}_p"] = number(coefficients.loc[term, "p-value"])
        out[f"logit.Survived.{key}_or"] = number(coefficients.loc[term, "Odds Ratio"])
    metrics = table(logit, "Model Metrics")
    for label, key in [
        ("N", "N"),
        ("Pseudo R-squared (McFadden)", "mcfadden"),
        ("Log likelihood", "loglik"),
        ("AIC", "AIC"),
        ("BIC", "BIC"),
        ("Accuracy", "accuracy"),
    ]:
        out[f"logit.Survived.{key}"] = number(metric(metrics, label))

    for prefix, row, column in [
        ("contingency.Survived_Sex", "Survived", "Sex"),
        ("contingency.Survived_Pclass", "Survived", "Pclass"),
        ("contingency.Survived_Embarked", "Survived", "Embarked"),
    ]:
        result = hypothesis.contingency_table(frame, row, column)
        tests = table(result, "Tests").set_index("Test")
        association = table(result, "Association").iloc[0]
        out[f"{prefix}.pearson"] = number(tests.loc["Pearson Chi-Square", "Statistic"])
        out[f"{prefix}.pearson_df"] = number(tests.loc["Pearson Chi-Square", "df"])
        out[f"{prefix}.pearson_p"] = number(tests.loc["Pearson Chi-Square", "p-value"])
        out[f"{prefix}.G"] = number(tests.loc["Likelihood-Ratio G", "Statistic"])
        out[f"{prefix}.G_p"] = number(tests.loc["Likelihood-Ratio G", "p-value"])
        out[f"{prefix}.cramers_v"] = number(association["Cramer's V"])
        out[f"{prefix}.min_expected"] = number(association["Min Expected"])
        fisher = optional_table(result, "Fisher Exact")
        if fisher is not None:
            out[f"{prefix}.fisher_p"] = number(fisher.iloc[0]["p-value"])

    variables = ["Age", "Fare", "SibSp", "Parch", "Pclass", "Survived"]
    corr = correlation.correlation_matrix(frame, variables)
    corr_matrix = table(corr, "Correlation Matrix").set_index("Variable")
    for index, first in enumerate(variables):
        for second in variables[index + 1:]:
            out[f"correlation.{first}_{second}"] = number(corr_matrix.loc[first, second])

    pca_result = multivariate.pca(frame, variables, n_components=len(variables), standardize=True)
    explained = table(pca_result, "Explained Variance")
    loadings = table(pca_result, "Loadings")
    out["pca.eigenvalues"] = [number(value) for value in explained["Eigenvalue"]]
    out["pca.varprop"] = [number(value) for value in explained["Variance Explained"]]
    out["pca.loadings"] = {
        str(row["Variable"]): [number(row[f"PC{i}"]) for i in range(1, len(variables) + 1)]
        for _, row in loadings.iterrows()
    }

    ml_frame = frame.dropna(subset=["Embarked"])
    ml_predictors = ["Sex", "Pclass", "Age", "Fare", "SibSp", "Parch", "Embarked"]
    ml_models = {
        "cart": predictive.cart(
            ml_frame, "Survived", ml_predictors, criterion="classification",
            max_depth=4, min_leaf=7, cp=0.0, validation=0, seed=12345,
        ),
        "random_forest": predictive.random_forest(
            ml_frame, "Survived", ml_predictors, criterion="classification",
            trees=300, mtry=None, min_leaf=1, validation=0, seed=12345,
        ),
        "neural": predictive.neural_network(
            ml_frame, "Survived", ml_predictors, criterion="classification",
            hidden=5, decay=0.01, max_iter=200, validation=0, seed=12345,
        ),
    }
    for name, result in ml_models.items():
        out.update(add_classification_model(name, result))

    out["environment"] = {
        "python": ".".join(str(part) for part in __import__("sys").version_info[:3]),
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
    OUT.write_text(json.dumps(out, indent=2, allow_nan=True), encoding="utf-8")
    print(f"Wrote {len(out)} Python metrics to {OUT}")


if __name__ == "__main__":
    main()
