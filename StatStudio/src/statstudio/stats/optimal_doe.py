from __future__ import annotations

import itertools
import math
from typing import Sequence

import numpy as np
import polars as pl

from statstudio.core.table import DataTable
from statstudio.stats.common import display_formula
from statstudio.stats.results import AnalysisResult
from statstudio.stats.doe import Factor


def _model_matrix(coded: np.ndarray) -> np.ndarray:
    columns = [np.ones(len(coded))]
    columns.extend(coded[:, index] for index in range(coded.shape[1]))
    if coded.shape[1] >= 2:
        for first, second in itertools.combinations(range(coded.shape[1]), 2):
            columns.append(coded[:, first] * coded[:, second])
    return np.column_stack(columns)


def _d_efficiency(coded: np.ndarray) -> float:
    matrix = _model_matrix(coded)
    try:
        sign, logdet = np.linalg.slogdet(matrix.T @ matrix)
    except Exception:
        return -np.inf
    if sign <= 0:
        return -np.inf
    return float(100.0 * np.exp(logdet / matrix.shape[1]) / len(coded))


def _criterion_score(coded: np.ndarray, criterion: str, moment: np.ndarray) -> float:
    matrix = _model_matrix(coded)
    gram = matrix.T @ matrix
    try:
        sign, logdet = np.linalg.slogdet(gram)
    except Exception:
        return -np.inf
    if sign <= 0 or not np.isfinite(logdet):
        return -np.inf
    try:
        if int(np.linalg.matrix_rank(gram)) < gram.shape[0]:
            return -np.inf
        inverse = np.linalg.inv(gram)
    except Exception:
        return -np.inf
    if criterion == "D":
        return float(logdet)
    if criterion == "A":
        return -float(np.trace(inverse))
    return -float(np.trace(moment @ inverse))


def _criterion_metadata(coded: np.ndarray, criterion: str, moment: np.ndarray) -> dict:
    matrix = _model_matrix(coded)
    gram = matrix.T @ matrix
    inverse = np.linalg.inv(gram)
    return {
        "criterion": criterion,
        "d_efficiency": _d_efficiency(coded),
        "a_criterion": float(np.trace(inverse)),
        "i_criterion": float(np.trace(moment @ inverse)),
        "rank": int(np.linalg.matrix_rank(matrix)),
        "condition_number": float(np.linalg.cond(gram)),
    }


def optimal_design(
    factors: Sequence[Factor],
    runs: int | None = None,
    criterion: str = "D",
    starts: int = 20,
    seed: int = 42,
    exact: bool | None = None,
) -> DataTable:
    if not factors:
        raise ValueError("At least one factor is required.")
    k = len(factors)
    candidate_levels = [-1.0, 0.0, 1.0]
    candidates = np.array(list(itertools.product(candidate_levels, repeat=k)), dtype=float)
    runs = int(runs or min(len(candidates), 2 ** k + 2 * k + max(2, k)))
    runs = max(k + 2, runs)
    criterion = criterion.upper()
    if criterion not in {"D", "A", "I"}:
        raise ValueError("Criterion must be D, A, or I.")
    candidate_matrix = _model_matrix(candidates)
    moment = candidate_matrix.T @ candidate_matrix / max(1, len(candidate_matrix))
    rng = np.random.default_rng(seed)
    best_design = None
    best_score = -np.inf
    combination_count = math.comb(len(candidates) + runs - 1, runs)
    use_exact = combination_count <= 200_000 if exact is None else exact
    search_method = "exact" if use_exact else "coordinate-exchange"
    if use_exact:
        for indices in itertools.combinations_with_replacement(range(len(candidates)), runs):
            design = candidates[list(indices)].copy()
            score = _criterion_score(design, criterion, moment)
            if score > best_score:
                best_score = score
                best_design = design
    else:
        for _ in range(max(1, starts)):
            indices = rng.choice(len(candidates), size=runs, replace=True)
            design = candidates[indices].copy()
            score = _criterion_score(design, criterion, moment)
            improved = True
            while improved:
                improved = False
                for row in range(runs):
                    current = design[row].copy()
                    for candidate in candidates:
                        if np.array_equal(candidate, current):
                            continue
                        trial = design.copy()
                        trial[row] = candidate
                        trial_score = _criterion_score(trial, criterion, moment)
                        if trial_score > score + 1e-12:
                            design = trial
                            score = trial_score
                            current = candidate.copy()
                            improved = True
            if score > best_score:
                best_score = score
                best_design = design
    if best_design is None:
        raise ValueError("Could not construct an optimal design.")
    metrics = _criterion_metadata(best_design, criterion, moment)
    if metrics["rank"] < _model_matrix(best_design).shape[1]:
        raise ValueError("The optimal design is rank deficient; increase the number of runs.")
    _, inverse, counts = np.unique(best_design, axis=0, return_inverse=True, return_counts=True)
    replicate_number = np.zeros(runs, dtype=int)
    seen = np.zeros(len(counts), dtype=int)
    for position, row_index in enumerate(inverse):
        seen[row_index] += 1
        replicate_number[position] = seen[row_index]
    frame = pl.DataFrame({
        "Std Order": np.arange(1, runs + 1),
        "Run Order": rng.permutation(np.arange(1, runs + 1)),
        "Replicate": replicate_number,
        "Point Type": ["Optimal"] * runs,
    })
    for index, factor in enumerate(factors):
        frame = frame.with_columns(
            pl.Series(
                factor.name,
                [factor.actual(float(value)) for value in best_design[:, index]],
            )
        )
    table = DataTable(
        frame,
        name=f"{criterion.upper()}-Optimal Design",
        source="Optimal DOE",
        metadata={
            "design": {
                "design_type": f"{criterion}-Optimal",
                "factors": [factor.to_dict() for factor in factors],
                "generators": [],
                "resolution": "",
                "replicate": int(counts.max()),
                "center_points": 0,
                "randomize": True,
                "seed": seed,
                "notes": f"{criterion}-optimal {search_method} design.",
                **metrics,
                "score": best_score,
                "search": search_method,
            }
        },
    )
    for factor in factors:
        if factor.name in table.specs:
            table.specs[factor.name].units = factor.units
            table.specs[factor.name].modeling_type = "continuous"
    return table


def mixture_design(
    components: Sequence[str],
    levels: int = 3,
    total: float = 1.0,
    seed: int = 42,
) -> DataTable:
    components = [str(name) for name in components]
    if len(components) < 2:
        raise ValueError("At least two mixture components are required.")
    if levels < 2 or levels > 6:
        raise ValueError("Mixture levels must be between 2 and 6.")
    step_count = levels - 1
    rows = []
    for composition in itertools.product(range(step_count + 1), repeat=len(components)):
        if sum(composition) != step_count:
            continue
        rows.append({name: total * value / step_count for name, value in zip(components, composition)})
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    frame = pl.DataFrame([rows[index] for index in order])
    frame = frame.with_columns(
        pl.Series("Std Order", np.arange(1, frame.height + 1)),
        pl.Series("Run Order", np.arange(1, frame.height + 1)),
        pl.lit(1).alias("Replicate"),
        pl.lit("Mixture").alias("Point Type"),
    ).select(["Std Order", "Run Order", "Replicate", "Point Type", *components])
    table = DataTable(
        frame,
        name="Mixture Design",
        source="Mixture DOE",
        metadata={
            "design": {
                "design_type": "Mixture",
                "mixture": True,
                "components": components,
                "factors": [{"name": name, "low": 0.0, "high": total, "units": ""} for name in components],
                "generators": [],
                "resolution": "",
                "replicate": 1,
                "center_points": 0,
                "randomize": True,
                "seed": seed,
                "notes": f"Simplex lattice mixture design with {levels} levels.",
            }
        },
    )
    for name in components:
        if name in table.specs:
            table.specs[name].modeling_type = "continuous"
    return table


def analyze_mixture(table: DataTable, response: str, order: int = 1) -> AnalysisResult:
    import statsmodels.api as sm

    info = table.metadata.get("design") or {}
    components = info.get("components") or [item.get("name") for item in info.get("factors", [])]
    components = [str(name) for name in components if name]
    if len(components) < 2:
        raise ValueError("This table has no mixture component metadata.")
    frame = table.analysis_df()
    if response not in frame.columns:
        raise KeyError(response)
    selected = components + [response]
    data = frame.select(
        [pl.col(name).cast(pl.Float64, strict=False).alias(name) for name in selected]
    ).drop_nulls().drop_nans()
    values = data.select(components).to_numpy().astype(float)
    labels = list(components)
    columns = [values[:, index] for index in range(values.shape[1])]
    if order >= 2:
        for first, second in itertools.combinations(range(values.shape[1]), 2):
            columns.append(values[:, first] * values[:, second])
            labels.append(f"{components[first]}:{components[second]}")
    matrix = np.column_stack(columns)
    model = sm.OLS(data[response].to_numpy(), matrix).fit()
    result = AnalysisResult(
        title=f"Mixture Analysis: {response}",
        analysis_type="mixture_analysis",
        params={"response": response, "components": components, "order": order},
        source_table=table.name,
    )
    result.add_table("Mixture Coefficients", pl.DataFrame({
        "Term": [display_formula(name) for name in labels],
        "Estimate": np.asarray(model.params),
        "Std Error": np.asarray(model.bse),
        "t": np.asarray(model.tvalues),
        "p-value": np.asarray(model.pvalues),
    }))
    result.add_table("Model Metrics", pl.DataFrame([{
        "Runs": data.height,
        "Components": len(components),
        "R-squared": model.rsquared,
        "Adjusted R-squared": model.rsquared_adj,
        "AIC": model.aic,
        "BIC": model.bic,
    }]))
    result.add_model("mixture_model", model)
    result.summary = f"Scheffe mixture model for {response} with R² = {model.rsquared:.4f} over {data.height} runs."
    return result
