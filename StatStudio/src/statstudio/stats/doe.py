from __future__ import annotations

import copy
import itertools
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import polars as pl
import statsmodels.formula.api as smf
from scipy import stats as _scipy_stats
from scipy.optimize import minimize
from statsmodels.stats.anova import anova_lm

from statstudio.core.table import DataTable
from statstudio.stats.common import display_formula, p_stars
from statstudio.stats.profiler import ProfilerFactor, ProfilerSession
from statstudio.stats.results import AnalysisResult


def _predict(model, frame: pl.DataFrame) -> np.ndarray:
    """Predict from a statsmodels formula model (which requires pandas)."""
    predicted = model.predict(frame.to_pandas())
    return np.asarray(predicted, dtype=float).reshape(-1)


def _metric_frame(rows: Sequence[tuple[Any, Any]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "Metric": [str(metric) for metric, _ in rows],
            "Value": pl.Series([value for _, value in rows], dtype=pl.Object),
        }
    )


def _abs_correlation(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.shape[1] == 0 or values.shape[0] == 0:
        return np.zeros((values.shape[1], values.shape[1]))
    centered = values - values.mean(axis=0)
    scale = values.std(axis=0)
    denominator = np.outer(scale, scale) * values.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = (centered.T @ centered) / denominator
    correlation = np.abs(correlation)
    correlation[~np.isfinite(correlation)] = 0.0
    return correlation


@dataclass
class Factor:
    name: str
    low: float = -1.0
    high: float = 1.0
    units: str = ""

    @property
    def center(self) -> float:
        return (self.low + self.high) / 2

    @property
    def half_range(self) -> float:
        return (self.high - self.low) / 2

    def actual(self, coded: float) -> float:
        return self.center + coded * self.half_range

    def coded(self, actual: float) -> float:
        if self.half_range == 0:
            return 0.0
        return (actual - self.center) / self.half_range

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["center"] = self.center
        payload["half_range"] = self.half_range
        return payload


def _q(name: str) -> str:
    return f'Q("{name}")'


def _randomize(rows: list[dict[str, Any]], seed: int | None) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    return [rows[int(i)] for i in order]


def _build_design_table(
    coded_rows: list[dict[str, Any]],
    factors: Sequence[Factor],
    design_type: str,
    *,
    point_types: list[str] | None = None,
    generators: list[str] | None = None,
    resolution: str = "",
    replicate: int = 1,
    center_points: int = 0,
    randomize: bool = True,
    seed: int | None = 42,
    notes: str = "",
) -> DataTable:
    expanded: list[dict[str, Any]] = []
    for replicate_index in range(1, replicate + 1):
        for row_index, row in enumerate(coded_rows):
            item = {
                "Std Order": len(expanded) + 1,
                "Replicate": replicate_index,
                "Point Type": (point_types[row_index] if point_types else "Factorial"),
            }
            for factor in factors:
                item[factor.name] = factor.actual(float(row[factor.name]))
            expanded.append(item)
    if randomize:
        expanded = _randomize(expanded, seed)
    for run_index, row in enumerate(expanded, start=1):
        row["Run Order"] = run_index
    columns = ["Std Order", "Run Order", "Replicate", "Point Type"] + [f.name for f in factors]
    frame = pl.DataFrame(expanded).select(columns)
    table = DataTable(
        frame,
        name=f"{design_type} Design",
        source=f"DOE {design_type}",
        metadata={
            "design": {
                "design_type": design_type,
                "factors": [f.to_dict() for f in factors],
                "generators": generators or [],
                "resolution": resolution,
                "replicate": replicate,
                "center_points": center_points,
                "randomize": randomize,
                "seed": seed,
                "notes": notes,
            }
        },
    )
    for factor in factors:
        if factor.name in table.specs:
            table.specs[factor.name].units = factor.units
            table.specs[factor.name].modeling_type = "continuous"
    return table


def full_factorial(
    factors: Sequence[Factor],
    replicates: int = 1,
    center_points: int = 0,
    randomize: bool = True,
    seed: int | None = 42,
) -> DataTable:
    if not factors:
        raise ValueError("At least one factor is required.")
    if len(factors) > 10:
        raise ValueError("Full factorial designs are limited to 10 factors.")
    rows = []
    point_types = []
    for values in itertools.product([-1.0, 1.0], repeat=len(factors)):
        rows.append({factor.name: value for factor, value in zip(factors, values)})
        point_types.append("Factorial")
    for _ in range(center_points):
        rows.append({factor.name: 0.0 for factor in factors})
        point_types.append("Center")
    return _build_design_table(
        rows,
        factors,
        "Full Factorial",
        point_types=point_types,
        replicate=replicates,
        center_points=center_points,
        randomize=randomize,
        seed=seed,
        notes=f"2^{len(factors)} full factorial.",
    )


def _default_generators(k: int, p: int, resolution: str) -> list[list[int]]:
    base = k - p
    if p == 0:
        return []
    if p == 1:
        return [list(range(base))]
    wanted = {"III": 2, "IV": 3, "V": 4, "VI": 5, "VII": 6}.get(resolution.upper(), 3)
    wanted = min(wanted, base)
    combinations = [list(combo) for combo in itertools.combinations(range(base), wanted)]
    if len(combinations) < p:
        all_combinations = []
        for size in range(max(2, wanted), base + 1):
            all_combinations.extend(list(c) for c in itertools.combinations(range(base), size))
        combinations = all_combinations
    if len(combinations) < p:
        raise ValueError("Not enough factor combinations to construct this fractional design.")
    return combinations[:p]


def _generator_expression(factors: Sequence[Factor], extra_index: int, generator: list[int]) -> str:
    base = "*".join(factors[i].name or f"F{i + 1}" for i in generator)
    return f"{factors[extra_index].name or 'F' + str(extra_index + 1)}={base}"


_FRACTIONAL_CATALOG: dict[tuple[int, str], list[list[int]]] = {
    (3, "III"): [[0, 1]],
    (4, "IV"): [[0, 1, 2]],
    (5, "III"): [[0, 1], [0, 2]],
    (6, "IV"): [[0, 1, 2], [0, 1, 3]],
    (7, "IV"): [[0, 1, 2], [0, 1, 3], [0, 2, 3]],
    (8, "V"): [[0, 1, 2, 3], [0, 1, 4, 5]],
}


def _design_resolution(base: int, generators: Sequence[Sequence[int]], fallback: str) -> str:
    words = [frozenset([base + offset, *generator]) for offset, generator in enumerate(generators)]
    relations: set[frozenset[int]] = set()
    for count in range(1, len(words) + 1):
        for combination in itertools.combinations(words, count):
            tally: dict[int, int] = {}
            for word in combination:
                for index in word:
                    tally[index] = tally.get(index, 0) + 1
            relation = frozenset(index for index, occurrences in tally.items() if occurrences % 2)
            if relation:
                relations.add(relation)
    word_lengths = [len(relation) for relation in relations]
    minimum_length = min(word_lengths) if word_lengths else 0
    return {
        2: "II",
        3: "III",
        4: "IV",
        5: "V",
        6: "VI",
        7: "VII",
        8: "VIII",
    }.get(minimum_length, fallback)


def _resolution_rank(value: str) -> int:
    return {"II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8}.get(value.upper(), 0)


def fractional_factorial(
    factors: Sequence[Factor],
    resolution: str = "Auto",
    replicates: int = 1,
    center_points: int = 0,
    randomize: bool = True,
    seed: int | None = 42,
    generators: list[list[int]] | None = None,
) -> DataTable:
    k = len(factors)
    if k < 3:
        raise ValueError("Fractional factorial designs need at least three factors.")
    if k > 10:
        raise ValueError("Fractional factorial designs are limited to 10 factors.")
    requested = resolution.upper()
    if requested == "AUTO":
        requested = "III" if k < 4 else "IV"
    if requested not in {"III", "IV", "V", "VI", "VII", "VIII"}:
        raise ValueError("Resolution must be Auto, III, IV, V, VI, VII, or VIII.")
    explicit_generators = generators is not None
    p = len(generators) if generators is not None else 0
    if generators is None:
        catalog = _FRACTIONAL_CATALOG.get((k, requested))
        if catalog is not None:
            generators = catalog
            p = len(generators)
        else:
            best = None
            for candidate_p in range(k - 2, 0, -1):
                try:
                    candidate = _default_generators(k, candidate_p, requested)
                except ValueError:
                    continue
                candidate_base = k - candidate_p
                actual = _design_resolution(candidate_base, candidate, requested)
                if _resolution_rank(actual) >= _resolution_rank(requested):
                    best = (candidate_p, candidate)
                    break
            if best is None:
                raise ValueError(f"No fractional factorial for {k} factors at resolution {requested}.")
            p, generators = best
    else:
        p = len(generators)
    base = k - p
    if base < 2:
        raise ValueError("Too many generators for the number of factors.")
    if len(generators) != p:
        raise ValueError("Generator count does not match the number of added factors.")
    coded_rows = []
    point_types = []
    for base_values in itertools.product([-1.0, 1.0], repeat=base):
        row = {factors[i].name: value for i, value in enumerate(base_values)}
        for offset, generator in enumerate(generators):
            value = 1.0
            for index in generator:
                value *= base_values[index]
            row[factors[base + offset].name] = value
        coded_rows.append(row)
        point_types.append("Fractional")
    for _ in range(center_points):
        coded_rows.append({factor.name: 0.0 for factor in factors})
        point_types.append("Center")
    expressions = [
        _generator_expression(factors, base + offset, generator)
        for offset, generator in enumerate(generators)
    ]
    actual_resolution = _design_resolution(base, generators, requested)
    if not explicit_generators and _resolution_rank(actual_resolution) < _resolution_rank(requested):
        raise ValueError(
            f"Requested resolution {requested} is not achievable with these generators; "
            f"realized resolution is {actual_resolution}."
        )
    return _build_design_table(
        coded_rows,
        factors,
        "Fractional Factorial",
        point_types=point_types,
        generators=expressions,
        resolution=actual_resolution,
        replicate=replicates,
        center_points=center_points,
        randomize=randomize,
        seed=seed,
        notes=f"2^({k}-{p}) fractional factorial, generators: {', '.join(expressions)}.",
    )


def _hadamard(runs: int) -> np.ndarray:
    if runs < 2 or runs % 4 != 0:
        raise ValueError("Hadamard screening designs need a run count divisible by four.")
    if runs & (runs - 1) == 0:
        matrix = np.array([[1.0]])
        while matrix.shape[0] < runs:
            matrix = np.block([[matrix, matrix], [matrix, -matrix]])
        return matrix
    q = runs - 1
    if q < 3 or any(q % divisor == 0 for divisor in range(2, int(q**0.5) + 1)):
        raise ValueError(f"No screening construction is available for {runs} runs.")
    if q % 4 != 3:
        raise ValueError(f"No screening construction is available for {runs} runs.")
    residues = {(value * value) % q for value in range(1, q)}
    q_matrix = np.zeros((q, q), dtype=float)
    for i in range(q):
        for j in range(q):
            if i != j:
                q_matrix[i, j] = 1.0 if (j - i) % q in residues else -1.0
    ones = np.ones((1, q), dtype=float)
    ones_column = np.ones((q, 1), dtype=float)
    return np.block([[np.array([[1.0]]), ones], [ones_column, q_matrix - np.eye(q)]])


def screening_design(
    factors: Sequence[Factor],
    runs: int = 16,
    center_points: int = 0,
    randomize: bool = True,
    seed: int | None = 42,
) -> DataTable:
    if runs not in {8, 12, 16, 20, 24, 32, 44, 48, 64}:
        raise ValueError("Screening designs support 8, 12, 16, 20, 24, 32, 44, 48, or 64 runs.")
    if len(factors) > runs - 1:
        raise ValueError(f"{runs} runs support at most {runs - 1} factors.")
    matrix = _hadamard(runs)
    design = matrix[:, 1 : len(factors) + 1]
    coded_rows = []
    for row in design:
        coded_rows.append({factor.name: float(value) for factor, value in zip(factors, row)})
    for _ in range(center_points):
        coded_rows.append({factor.name: 0.0 for factor in factors})
    point_types = ["Screening"] * len(design) + ["Center"] * center_points
    return _build_design_table(
        coded_rows,
        factors,
        "Plackett-Burman Screening",
        point_types=point_types,
        center_points=center_points,
        randomize=randomize,
        seed=seed,
        notes="Hadamard-based screening design.",
    )


def central_composite(
    factors: Sequence[Factor],
    alpha: float | None = None,
    center_points: int = 4,
    replicates: int = 1,
    randomize: bool = True,
    seed: int | None = 42,
) -> DataTable:
    k = len(factors)
    if k < 2:
        raise ValueError("Central composite designs need at least two factors.")
    if k > 7:
        raise ValueError("Central composite designs are limited to seven factors.")
    if alpha is None:
        alpha = (2**k) ** 0.25
    if alpha <= 0:
        raise ValueError("Alpha must be positive.")
    coded_rows = []
    point_types = []
    for values in itertools.product([-1.0, 1.0], repeat=k):
        coded_rows.append({factor.name: value for factor, value in zip(factors, values)})
        point_types.append("Factorial")
    for index in range(k):
        for sign in (-1.0, 1.0):
            row = {factor.name: 0.0 for factor in factors}
            row[factors[index].name] = sign * alpha
            coded_rows.append(row)
            point_types.append("Axial")
    for _ in range(center_points):
        coded_rows.append({factor.name: 0.0 for factor in factors})
        point_types.append("Center")
    return _build_design_table(
        coded_rows,
        factors,
        "Central Composite",
        point_types=point_types,
        replicate=replicates,
        center_points=center_points,
        randomize=randomize,
        seed=seed,
        notes=f"Rotatable central composite design with alpha = {alpha:.4g}.",
    )


def box_behnken(
    factors: Sequence[Factor],
    center_points: int = 3,
    replicates: int = 1,
    randomize: bool = True,
    seed: int | None = 42,
) -> DataTable:
    k = len(factors)
    if k < 3:
        raise ValueError("Box-Behnken designs need at least three factors.")
    if k > 7:
        raise ValueError("Box-Behnken designs are limited to seven factors.")
    coded_rows = []
    for first, second in itertools.combinations(range(k), 2):
        for first_value in (-1.0, 1.0):
            for second_value in (-1.0, 1.0):
                row = {factor.name: 0.0 for factor in factors}
                row[factors[first].name] = first_value
                row[factors[second].name] = second_value
                coded_rows.append(row)
    for _ in range(center_points):
        coded_rows.append({factor.name: 0.0 for factor in factors})
    point_types = ["Edge"] * (len(coded_rows) - center_points) + ["Center"] * center_points
    return _build_design_table(
        coded_rows,
        factors,
        "Box-Behnken",
        point_types=point_types,
        replicate=replicates,
        center_points=center_points,
        randomize=randomize,
        seed=seed,
        notes="Box-Behnken response surface design.",
    )


def design_info(table: DataTable) -> dict[str, Any] | None:
    payload = table.metadata.get("design")
    return payload if isinstance(payload, dict) else None


def design_factors(table: DataTable) -> list[Factor]:
    info = design_info(table)
    if not info:
        return []
    if info.get("design_type") == "Custom":
        raise ValueError("Use the custom DOE analysis and diagnostics for this design.")
    return [Factor(**{k: v for k, v in item.items() if k in {"name", "low", "high", "units"}}) for item in info.get("factors", [])]


def _coded_frame(table: DataTable, factors: Sequence[Factor], response: str) -> pl.DataFrame:
    frame = table.analysis_df()
    expressions = []
    for factor in factors:
        if factor.name not in frame.columns:
            raise KeyError(f"Factor column missing: {factor.name}")
        if factor.half_range:
            expressions.append(
                (
                    (pl.col(factor.name).cast(pl.Float64, strict=False) - factor.center)
                    / factor.half_range
                ).alias(factor.name)
            )
        else:
            expressions.append(pl.lit(0.0).alias(factor.name))
    if response not in frame.columns:
        raise KeyError(f"Response column missing: {response}")
    expressions.append(pl.col(response).cast(pl.Float64, strict=False).alias(response))
    if "Block" in frame.columns:
        expressions.append(pl.col("Block").cast(pl.Utf8).alias("Block"))
    return frame.select(expressions).drop_nulls().drop_nans()


def _model_terms(
    factors: Sequence[Factor],
    order: int,
    include_block: bool = False,
    frame: pl.DataFrame | None = None,
) -> list[str]:
    names = [f.name for f in factors]
    terms = [_q(name) for name in names]
    if order >= 2:
        terms.extend(f"{_q(first)}:{_q(second)}" for first, second in itertools.combinations(names, 2))
        quadratic = [
            name for name in names if frame is None or frame[name].n_unique() > 2
        ]
        terms.extend(f'I({_q(name)}**2)' for name in quadratic)
    if order >= 3:
        terms.extend(
            f"{_q(first)}:{_q(second)}:{_q(third)}"
            for first, second, third in itertools.combinations(names, 3)
        )
    if include_block:
        terms.append(_q("Block"))
    return terms


def fit_design_model(table: DataTable, response: str, order: int = 2):
    factors = design_factors(table)
    if not factors:
        raise ValueError("This table has no DOE design metadata.")
    frame = _coded_frame(table, factors, response)
    formula = f"{_q(response)} ~ " + " + ".join(_model_terms(factors, order, frame=frame))
    model = smf.ols(formula, data=frame.to_pandas()).fit()
    return model, factors, frame


def _effect_value(name: str, value: float) -> float:
    if name == "Intercept" or "Block" in name:
        return np.nan
    if name.startswith("I(") and "**2" in name.replace(" ", ""):
        return float(value)
    return float(2 * value)


def analyze_design(
    table: DataTable,
    response: str,
    order: int = 2,
    optimize: str | None = None,
) -> AnalysisResult:
    factors = design_factors(table)
    if not factors:
        raise ValueError("This table has no DOE design metadata. Create a design with StatStudio first.")
    if order not in {1, 2, 3}:
        raise ValueError("Model order must be 1 (main), 2 (full quadratic), or 3 (quadratic plus three-way interactions, without cubic terms).")
    frame = _coded_frame(table, factors, response)
    include_block = "Block" in frame.columns and frame["Block"].n_unique() > 1
    terms = _model_terms(factors, order, include_block=include_block, frame=frame)
    if frame.height <= len(terms) + 1:
        raise ValueError("Not enough runs to fit the requested model with residual degrees of freedom.")
    formula = f"{_q(response)} ~ " + " + ".join(terms)
    model = smf.ols(formula, data=frame.to_pandas()).fit()
    coefficients = pl.DataFrame(
        {
            "Term": [display_formula(name) for name in model.params.index],
            "Estimate": np.asarray(model.params),
            "Std Error": np.asarray(model.bse),
            "t": np.asarray(model.tvalues),
            "p-value": np.asarray(model.pvalues),
            "Effect": [_effect_value(name, value) for name, value in model.params.items()],
            "Significance": [p_stars(p) for p in np.asarray(model.pvalues)],
        }
    )
    effects = (
        coefficients.filter(pl.col("Term") != "Intercept")
        .with_columns(pl.col("t").abs().alias("Abs t"))
        .sort("Abs t", descending=True)
    )
    result = AnalysisResult(
        title=f"DOE Analysis: {response}",
        analysis_type="doe_analysis",
        params={"response": response, "order": order, "optimize": optimize},
        source_table=table.name,
    )
    result.add_table("Model Coefficients", coefficients)
    result.add_table("Effects (sorted by |t|)", effects)
    result.add_table(
        "Model Metrics",
        _metric_frame(
            [
                ("Design", design_info(table).get("design_type", "DOE") if design_info(table) else "DOE"),
                ("Runs", frame.height),
                ("Model terms", len(terms)),
                ("R-squared", model.rsquared),
                ("Adjusted R-squared", model.rsquared_adj),
                ("F statistic", model.fvalue),
                ("Model p-value", model.f_pvalue),
                ("RMSE", float(np.sqrt(model.mse_resid))),
                ("AIC", model.aic),
                ("BIC", model.bic),
            ]
        ),
    )
    try:
        anova = anova_lm(model, typ=2).reset_index().rename(columns={"index": "Source"})
        anova["Source"] = anova["Source"].map(display_formula)
        result.add_table("ANOVA", pl.from_pandas(anova))
    except Exception:
        pass
    alias = _alias_table(model)
    if not alias.is_empty():
        result.add_table("Alias Structure", alias)
    lack_of_fit = _lack_of_fit_table(frame, factors, response, model)
    if lack_of_fit is not None:
        result.add_table("Lack of Fit", lack_of_fit)
    result.add_plot("doe_pareto", {}, title="Pareto Plot of Standardized Effects", data=effects)
    main_effects = _main_effects_frame(model, factors, response)
    result.add_table("Main Effects", main_effects)
    result.add_plot("main_effects", {"factor": "Factor", "level": "Level", "response": "Predicted"}, title="Main Effects", data=main_effects)
    interactions = _interaction_frame(model, factors)
    if not interactions.is_empty():
        result.add_table("Interaction Predictions", interactions)
        result.add_plot("interaction", {"factor1": "Factor 1", "level1": "Level 1", "factor2": "Factor 2", "level2": "Level 2", "response": "Predicted"}, title="Interaction Plots", data=interactions)
    if len(factors) >= 2:
        contour = _contour_frame(model, factors)
        surface_params = {"x": "Factor 1", "y": "Factor 2", "z": "Predicted", "x_label": factors[0].name, "y_label": factors[1].name}
        result.add_plot("doe_contour", surface_params, title="Response Contour", data=contour)
        result.add_plot("doe_surface", surface_params, title="Response Surface", data=contour)
    profiler = _profiler_frame(model, factors, response)
    result.add_table("Prediction Profiler", profiler)
    result.add_plot("profiler", {"factor": "Factor", "level": "Level", "predicted": "Predicted", "x_label": "Actual Level"}, title="Prediction Profiler", data=profiler)
    if order == 3:
        result.notes = (
            "Order 3 includes main effects, two-factor interactions, quadratic terms, "
            "and three-factor interactions. It does not include cubic terms or "
            "quadratic-by-linear terms."
        )
    result.add_model("doe_model", model)
    result.add_model("doe_factors", factors)
    try:
        result.profiler_session = _profiler_session(model, factors, response)
    except Exception:
        result.profiler_session = None
    if optimize in {"max", "maximize", "min", "minimize"}:
        optimum = _optimize(model, factors, response, maximize=optimize.startswith("max"))
        result.add_table("Optimized Settings", optimum)
        result.summary = (
            f"{model.rsquared:.4f} R-squared, model p = {model.f_pvalue:.4g}. "
            f"Optimum predicted {response}: {float(optimum['Predicted Response'][0]):.6g}."
        )
    else:
        result.summary = f"{model.rsquared:.4f} R-squared, adjusted R² = {model.rsquared_adj:.4f}, model p = {model.f_pvalue:.4g}, N = {frame.height}."
    info = design_info(table) or {}
    notes = []
    if info.get("resolution"):
        notes.append(f"Design resolution: {info['resolution']}. Generators: {', '.join(info.get('generators', [])) or 'none'}.")
    if notes:
        result.notes = " ".join(notes)
    try:
        diagnostics = design_diagnostics(table)
        result.tables.extend(diagnostics.tables)
    except Exception:
        pass
    return result


def _alias_table(model) -> pl.DataFrame:
    values = np.asarray(model.model.exog, dtype=float)
    columns = list(model.model.exog_names)
    rows = []
    if values.shape[1] >= 2:
        correlation = _abs_correlation(values)
        for first_index, first in enumerate(columns):
            for second_index, second in enumerate(columns[first_index + 1:], start=first_index + 1):
                value = correlation[first_index, second_index]
                if np.isfinite(value) and value >= 0.999:
                    rows.append({"Term 1": display_formula(first), "Term 2": display_formula(second), "Absolute correlation": float(value)})
    try:
        _, singular, vectors = np.linalg.svd(values, full_matrices=True)
        tolerance = max(values.shape) * np.finfo(float).eps * (singular[0] if singular.size else 1.0)
        for vector in vectors:
            norm = float(np.linalg.norm(vector))
            if norm == 0 or float(np.linalg.norm(values @ vector)) > tolerance * norm:
                continue
            coefficients = np.asarray(vector) / float(np.max(np.abs(vector)))
            terms = [
                (float(coefficient), display_formula(name))
                for coefficient, name in zip(coefficients, columns)
                if abs(coefficient) > 1e-8
            ]
            if len(terms) < 2:
                continue
            expression = " ".join(f"{coefficient:+.4g}*{name}" for coefficient, name in terms)
            rows.append({"Term 1": expression, "Term 2": "Exact dependency", "Absolute correlation": 1.0})
    except Exception:
        pass
    if not rows:
        return pl.DataFrame(
            schema={
                "Term 1": pl.Utf8,
                "Term 2": pl.Utf8,
                "Absolute correlation": pl.Float64,
            }
        )
    return pl.DataFrame(rows)


def _lack_of_fit_table(frame: pl.DataFrame, factors: Sequence[Factor], response: str, model) -> pl.DataFrame | None:
    factor_columns = [factor.name for factor in factors]
    groups = frame.group_by(factor_columns).agg(
        pl.col(response).count().alias("__n__"),
        ((pl.col(response) - pl.col(response).mean()) ** 2).sum().alias("__sse__"),
    )
    sizes = groups["__n__"].to_list()
    pure_df = int(sum(max(0, int(size) - 1) for size in sizes))
    if pure_df <= 0:
        return None
    pure_sse = float(groups["__sse__"].sum())
    lack_df = int(model.df_resid - pure_df)
    if lack_df <= 0:
        return None
    lack_sse = max(0.0, float(model.ssr) - pure_sse)
    ms_lack = lack_sse / lack_df
    ms_pure = pure_sse / pure_df
    f_value = ms_lack / ms_pure if ms_pure else np.nan
    p_value = float(_scipy_stats.f.sf(f_value, lack_df, pure_df)) if np.isfinite(f_value) else np.nan
    return pl.DataFrame([
        {"Source": "Lack of Fit", "SS": lack_sse, "DF": lack_df, "MS": ms_lack, "F": f_value, "p-value": p_value},
        {"Source": "Pure Error", "SS": pure_sse, "DF": pure_df, "MS": ms_pure, "F": np.nan, "p-value": np.nan},
    ])


def _profiler_session(model, factors: Sequence[Factor], response: str, points: int = 9) -> ProfilerSession:
    profiler_factors = [
        ProfilerFactor(
            factor.name,
            "continuous",
            low=factor.low,
            high=factor.high,
            current=factor.center,
            initial=factor.center,
            units=factor.units,
        )
        for factor in factors
    ]

    def predict(settings: dict[str, Any]) -> float:
        coded = {
            factor.name: factor.coded(float(settings.get(factor.name, factor.center)))
            for factor in factors
        }
        return float(_predict(model, _settings_frame(factors, coded, model))[0])

    return ProfilerSession(
        response=response,
        factors=profiler_factors,
        predict=predict,
        response_label=response,
        points=points,
    )


def _profiler_frame(model, factors: Sequence[Factor], response: str, points: int = 9) -> pl.DataFrame:
    rows = []
    for factor in factors:
        for value in np.linspace(-1.0, 1.0, max(3, points)):
            settings = {item.name: 0.0 for item in factors}
            settings[factor.name] = float(value)
            predicted = float(_predict(model, _settings_frame(factors, settings, model))[0])
            rows.append({"Factor": factor.name, "Level": factor.actual(float(value)), "Coded": float(value), "Predicted": predicted})
    return pl.DataFrame(rows)


def prediction_profiler(
    table: DataTable,
    response: str,
    order: int = 2,
    points: int = 9,
) -> AnalysisResult:
    factors = design_factors(table)
    if not factors:
        raise ValueError("This table has no DOE design metadata.")
    frame = _coded_frame(table, factors, response)
    formula = f"{_q(response)} ~ " + " + ".join(_model_terms(factors, order, frame=frame))
    model = smf.ols(formula, data=frame.to_pandas()).fit()
    profiler = _profiler_frame(model, factors, response, points)
    result = AnalysisResult(
        title=f"Prediction Profiler: {response}",
        analysis_type="prediction_profiler",
        params={"response": response, "order": order, "points": points},
        source_table=table.name,
    )
    result.add_table("Profiler Grid", profiler)
    result.add_plot("profiler", {"factor": "Factor", "level": "Level", "predicted": "Predicted"}, title="Prediction Profiler", data=profiler)
    if order == 3:
        result.notes = (
            "Order 3 includes main effects, two-factor interactions, quadratic terms, "
            "and three-factor interactions. It does not include cubic terms or "
            "quadratic-by-linear terms."
        )
    result.add_model("doe_model", model)
    result.add_model("doe_factors", factors)
    try:
        result.profiler_session = _profiler_session(model, factors, response, points)
    except Exception:
        result.profiler_session = None
    result.summary = f"Prediction profiler for {response} across {len(factors)} factor(s), holding other factors at their center."
    return result


def _settings_frame(factors: Sequence[Factor], values: dict[str, float], model=None) -> pl.DataFrame:
    row = {factor.name: values.get(factor.name, 0.0) for factor in factors}
    if model is not None and any("Block" in str(name) for name in getattr(model.model, "exog_names", [])):
        data = getattr(model.model, "data", None)
        frame = getattr(data, "frame", None)
        if frame is not None and hasattr(frame, "columns") and "Block" in frame.columns:
            blocks = [value for value in frame["Block"].dropna().unique().tolist()]
            if blocks:
                row["Block"] = sorted(blocks, key=str)[0]
    return pl.DataFrame([row])


def _main_effects_frame(model, factors: Sequence[Factor], response: str) -> pl.DataFrame:
    rows = []
    for factor in factors:
        for level in (-1.0, 1.0):
            predicted = float(_predict(model, _settings_frame(factors, {factor.name: level}, model))[0])
            rows.append(
                {
                    "Factor": factor.name,
                    "Level": "Low" if level < 0 else "High",
                    "Coded Level": level,
                    "Predicted": predicted,
                }
            )
    return pl.DataFrame(rows)


def _interaction_frame(model, factors: Sequence[Factor]) -> pl.DataFrame:
    rows = []
    for first, second in itertools.combinations(factors, 2):
        for first_level in (-1.0, 1.0):
            for second_level in (-1.0, 1.0):
                values = {first.name: first_level, second.name: second_level}
                predicted = float(_predict(model, _settings_frame(factors, values, model))[0])
                rows.append(
                    {
                        "Factor 1": first.name,
                        "Level 1": "Low" if first_level < 0 else "High",
                        "Factor 2": second.name,
                        "Level 2": "Low" if second_level < 0 else "High",
                        "Predicted": predicted,
                    }
                )
    return pl.DataFrame(rows)


def _contour_frame(model, factors: Sequence[Factor], points: int = 25) -> pl.DataFrame:
    first, second = factors[0], factors[1]
    x_values = np.linspace(-1, 1, points)
    y_values = np.linspace(-1, 1, points)
    rows = []
    grid = []
    for x in x_values:
        row = []
        for y in y_values:
            settings = {factor.name: 0.0 for factor in factors}
            settings[first.name] = float(x)
            settings[second.name] = float(y)
            row.append(float(_predict(model, _settings_frame(factors, settings, model))[0]))
        grid.append(row)
    for i, x in enumerate(x_values):
        for j, y in enumerate(y_values):
            rows.append({"Factor 1": float(x), "Factor 2": float(y), "Predicted": grid[i][j]})
    return pl.DataFrame(rows)


def _optimize(model, factors: Sequence[Factor], response: str, maximize: bool = True) -> pl.DataFrame:
    def objective(values: np.ndarray) -> float:
        settings = {factor.name: float(value) for factor, value in zip(factors, values)}
        predicted = float(_predict(model, _settings_frame(factors, settings, model))[0])
        return -predicted if maximize else predicted

    starts = [np.zeros(len(factors))]
    rng = np.random.default_rng(123)
    starts.extend(rng.uniform(-1, 1, size=len(factors)) for _ in range(12))
    best = None
    for start in starts:
        try:
            outcome = minimize(objective, start, bounds=[(-1, 1)] * len(factors), method="L-BFGS-B")
        except Exception:
            continue
        if best is None or outcome.fun < best.fun:
            best = outcome
    if best is None:
        raise ValueError("Optimization failed.")
    coded = {factor.name: float(value) for factor, value in zip(factors, best.x)}
    actual = {factor.name: factor.actual(coded[factor.name]) for factor in factors}
    predicted = -best.fun if maximize else best.fun
    row = {
        "Objective": "Maximize" if maximize else "Minimize",
        "Predicted Response": predicted,
    }
    for factor in factors:
        row[f"{factor.name} (coded)"] = coded[factor.name]
        row[f"{factor.name} (actual)"] = actual[factor.name]
    return pl.DataFrame([row])


def predict_response(table: DataTable, response: str, order: int, settings: dict[str, float]) -> tuple[float, pl.DataFrame]:
    factors = design_factors(table)
    if not factors:
        raise ValueError("No DOE design metadata.")
    frame = _coded_frame(table, factors, response)
    formula = f"{_q(response)} ~ " + " + ".join(_model_terms(factors, order, frame=frame))
    model = smf.ols(formula, data=frame.to_pandas()).fit()
    coded = {factor.name: factor.coded(settings.get(factor.name, factor.center)) for factor in factors}
    predicted = float(_predict(model, _settings_frame(factors, coded, model))[0])
    return predicted, pl.DataFrame([settings])


def assign_blocks(table: DataTable, n_blocks: int) -> DataTable:
    if n_blocks < 1:
        raise ValueError("Number of blocks must be at least one.")
    frame = table.data
    factors = design_factors(table)
    block: np.ndarray | None = None
    if factors:
        expressions = []
        for factor in factors:
            if factor.half_range:
                expressions.append(
                    (
                        (pl.col(factor.name).cast(pl.Float64, strict=False) - factor.center)
                        / factor.half_range
                    ).alias(factor.name)
                )
            else:
                expressions.append(pl.lit(0.0).alias(factor.name))
        coded = frame.select(expressions)
        candidates: list[tuple[int, np.ndarray]] = []
        names = [factor.name for factor in factors]
        for size in range(2, len(names) + 1):
            for combination in itertools.combinations(names, size):
                product = coded.select(list(combination)).to_numpy().prod(axis=1)
                if np.unique(np.sign(product)).size > 1:
                    candidates.append((size, np.sign(product)))
        candidates.sort(key=lambda item: item[0], reverse=True)
        bits = max(1, int(np.ceil(np.log2(n_blocks)))) if n_blocks > 1 else 0
        chosen: list[np.ndarray] = []
        for _, product in candidates:
            if len(chosen) >= bits:
                break
            if all(not np.array_equal(product, other) for other in chosen):
                chosen.append(product)
        if chosen:
            codes = np.zeros(frame.height, dtype=int)
            for bit, product in enumerate(chosen):
                codes |= (product >= 0).astype(int) << bit
            block = codes % n_blocks + 1
    if block is None:
        block = (np.arange(frame.height) % n_blocks) + 1
    frame = frame.with_columns(pl.Series("Block", block))
    result = DataTable(frame, name=f"{table.name} (Blocked)", source=table.source, specs=table.specs, metadata=copy.deepcopy(table.metadata))
    info = result.metadata.get("design")
    if isinstance(info, dict):
        info["blocks"] = n_blocks
    result.modified = True
    return result


def fold_over(table: DataTable) -> DataTable:
    factors = design_factors(table)
    if not factors:
        raise ValueError("This table has no DOE design metadata.")
    frame = table.analysis_df()
    factorial = frame
    if "Point Type" in frame.columns:
        factorial = frame.filter(
            pl.col("Point Type")
            .cast(pl.Utf8)
            .str.to_lowercase()
            .is_in({"factorial", "fractional", "screening", "edge"})
        )
    if factorial.is_empty():
        factorial = frame
    mirrored = factorial.clone()
    for factor in factors:
        if factor.name not in mirrored.columns:
            raise KeyError(f"Factor column missing: {factor.name}")
        mirrored = mirrored.with_columns(
            (2 * factor.center - pl.col(factor.name).cast(pl.Float64, strict=False)).alias(factor.name)
        )
    factor_names = {factor.name for factor in factors}
    preserved = {"Std Order", "Run Order", "Replicate", "Point Type", "Block"}
    for column in frame.columns:
        if column not in mirrored.columns:
            mirrored = mirrored.with_columns(pl.lit(None, dtype=frame.schema[column]).alias(column))
        elif column not in factor_names and column not in preserved:
            mirrored = mirrored.with_columns(pl.lit(None, dtype=frame.schema[column]).alias(column))
    combined = pl.concat([frame, mirrored.select(frame.columns)], how="vertical_relaxed")
    expressions = []
    if "Std Order" in combined.columns:
        expressions.append(pl.Series("Std Order", np.arange(1, combined.height + 1)))
    if "Run Order" in combined.columns:
        expressions.append(pl.Series("Run Order", np.arange(1, combined.height + 1)))
    if expressions:
        combined = combined.with_columns(expressions)
    result = DataTable(combined, name=f"{table.name} (Fold-Over)", source=f"Fold-over of {table.name}", metadata=copy.deepcopy(table.metadata))
    info = result.metadata.get("design")
    if isinstance(info, dict):
        info["fold_over"] = True
    result.modified = True
    return result


def _design_matrix(table: DataTable) -> tuple[pl.DataFrame, list[str]]:
    factors = design_factors(table)
    if not factors:
        raise ValueError("This table has no DOE design metadata.")
    frame = table.analysis_df()
    expressions = []
    for factor in factors:
        if factor.half_range:
            expressions.append(
                (
                    (pl.col(factor.name).cast(pl.Float64, strict=False) - factor.center)
                    / factor.half_range
                ).alias(factor.name)
            )
        else:
            expressions.append(pl.lit(0.0).alias(factor.name))
    coded = frame.select(expressions).drop_nulls().drop_nans()
    return coded, [f.name for f in factors]


def design_diagnostics(table: DataTable) -> AnalysisResult:
    info = design_info(table) or {}
    if info.get("design_type") == "Custom":
        from statstudio.stats import custom_doe

        return custom_doe.design_diagnostics(table)
    coded, names = _design_matrix(table)
    matrix = coded.to_numpy().astype(float)
    n = matrix.shape[0]
    # Main-effects model matrix with intercept
    X = np.column_stack([np.ones(n), matrix])
    p = X.shape[1]
    try:
        moment = X.T @ X
        sign, logdet = np.linalg.slogdet(moment)
        d_efficiency = float(100.0 * np.exp(logdet / p) / n) if sign > 0 else np.nan
    except Exception:
        d_efficiency = np.nan
    lc = coded.with_columns(pl.lit(1.0).alias("Mean"))
    columns = list(lc.columns)
    values = lc.to_numpy().astype(float)
    corr = _abs_correlation(values)
    off_diagonal = corr.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    max_corr = float(np.nanmax(off_diagonal)) if off_diagonal.size else np.nan
    worst = None
    if off_diagonal.size:
        search = off_diagonal.copy()
        np.fill_diagonal(search, -np.inf)
        flat_index = int(np.nanargmax(search))
        row_index, column_index = np.unravel_index(flat_index, search.shape)
        worst = (columns[row_index], columns[column_index]) if np.isfinite(search[row_index, column_index]) else None
    plot_corr = corr.copy()
    zero_variance = np.isclose(values.std(axis=0), 0.0)
    plot_corr[zero_variance, :] = np.nan
    plot_corr[:, zero_variance] = np.nan
    np.fill_diagonal(plot_corr, 1.0)
    if np.any(zero_variance):
        plot_corr[np.diag_indices_from(plot_corr)] = np.where(zero_variance, np.nan, 1.0)
    matrix_dict = {
        columns[row_index]: {
            columns[column_index]: float(plot_corr[row_index, column_index])
            for column_index in range(len(columns))
        }
        for row_index in range(len(columns))
    }
    result = AnalysisResult(
        title="Design Diagnostics",
        analysis_type="doe_diagnostics",
        params={"design_type": info.get("design_type"), "factors": names},
        source_table=table.name,
    )
    result.add_table(
        "Design Summary",
        _metric_frame(
            [
                ("Design", info.get("design_type", "DOE")),
                ("Factors", len(names)),
                ("Runs", n),
                ("Blocks", info.get("blocks", 1)),
                ("Resolution", info.get("resolution") or "n/a"),
                ("Generators", ", ".join(info.get("generators", [])) or "none"),
                ("D-efficiency", d_efficiency),
                ("Max |correlation|", max_corr),
                ("Worst correlation", str(worst) if worst else ""),
            ]
        ),
    )
    result.add_plot("correlation_heatmap", {"columns": columns, "matrix": matrix_dict}, title="Factor Correlation", data=lc)
    result.summary = f"{info.get('design_type', 'DOE')} with {n} runs, D-efficiency {d_efficiency:.2f}%, max |correlation| {max_corr:.3f}."
    return result


def factorial_levels(
    factors: Sequence[Factor],
    levels: int = 3,
    replicates: int = 1,
    randomize: bool = True,
    seed: int | None = 42,
) -> DataTable:
    if not factors:
        raise ValueError("At least one factor is required.")
    if levels < 2 or levels > 5:
        raise ValueError("Only two to five levels are supported.")
    if len(factors) > 6:
        raise ValueError("Multi-level factorial designs are limited to six factors.")
    coded_levels = np.linspace(-1.0, 1.0, levels).tolist()
    rows = []
    point_types = []
    for values in itertools.product(coded_levels, repeat=len(factors)):
        rows.append({factor.name: value for factor, value in zip(factors, values)})
        point_types.append("Center" if all(abs(value) < 1e-9 for value in values) else f"{levels}-Level")
    if len(rows) > 1000:
        raise ValueError("The requested design exceeds 1000 runs.")
    return _build_design_table(
        rows,
        factors,
        f"{levels}-Level Factorial",
        point_types=point_types,
        replicate=replicates,
        randomize=randomize,
        seed=seed,
        notes=f"{levels}^{len(factors)} full factorial.",
    )


def replicate_design(table: DataTable, replicates: int = 1, randomize: bool = True, seed: int | None = 42) -> DataTable:
    factors = design_factors(table)
    if not factors:
        raise ValueError("This table has no DOE design metadata.")
    if replicates < 1:
        raise ValueError("Replicates must be at least one.")
    frame = table.analysis_df()
    pieces = []
    for replicate_index in range(1, replicates + 1):
        pieces.append(frame.with_columns(pl.lit(replicate_index).alias("Replicate")))
    combined = pl.concat(pieces, how="vertical_relaxed")
    if randomize:
        combined = combined.sample(fraction=1.0, shuffle=True, seed=seed)
    combined = combined.with_columns(
        pl.Series("Run Order", np.arange(1, combined.height + 1)),
        pl.Series("Std Order", np.arange(1, combined.height + 1)),
    )
    result = DataTable(combined, name=f"{table.name} (Replicated)", source=table.source, specs=table.specs, metadata=copy.deepcopy(table.metadata))
    info = result.metadata.get("design")
    if isinstance(info, dict):
        info["replicate"] = replicates
    result.modified = True
    return result


def fold_factor(table: DataTable, factor_name: str) -> DataTable:
    factors = design_factors(table)
    factor = next((item for item in factors if item.name == factor_name), None)
    if factor is None:
        raise KeyError(factor_name)
    frame = table.analysis_df()
    factorial = frame
    if "Point Type" in frame.columns:
        factorial = frame.filter(
            pl.col("Point Type")
            .cast(pl.Utf8)
            .str.to_lowercase()
            .is_in({"factorial", "fractional", "screening", "edge"})
        )
    if factorial.is_empty():
        factorial = frame
    mirrored = factorial.clone()
    mirrored = mirrored.with_columns(
        (2 * factor.center - pl.col(factor_name).cast(pl.Float64, strict=False)).alias(factor_name)
    )
    factor_names = {item.name for item in factors}
    preserved = {"Std Order", "Run Order", "Replicate", "Point Type", "Block"}
    for column in frame.columns:
        if column not in mirrored.columns:
            mirrored = mirrored.with_columns(pl.lit(None, dtype=frame.schema[column]).alias(column))
        elif column not in factor_names and column not in preserved:
            mirrored = mirrored.with_columns(pl.lit(None, dtype=frame.schema[column]).alias(column))
    combined = pl.concat([frame, mirrored.select(frame.columns)], how="vertical_relaxed")
    combined = combined.with_columns(
        pl.Series("Std Order", np.arange(1, combined.height + 1)),
        pl.Series("Run Order", np.arange(1, combined.height + 1)),
    )
    result = DataTable(combined, name=f"{table.name} (Fold {factor_name})", source=f"Fold over {factor_name} of {table.name}", specs=table.specs, metadata=copy.deepcopy(table.metadata))
    info = result.metadata.get("design")
    if isinstance(info, dict):
        info["fold_factor"] = factor_name
    result.modified = True
    return result


def add_axial_points(table: DataTable, alpha: float = 2.0) -> DataTable:
    factors = design_factors(table)
    if not factors:
        raise ValueError("This table has no DOE design metadata.")
    frame = table.analysis_df()
    rows = []
    for factor in factors:
        for sign in (-1.0, 1.0):
            row = {column: None for column in frame.columns}
            for item in factors:
                row[item.name] = item.center
            row[factor.name] = factor.actual(sign * alpha)
            row["Point Type"] = "Axial"
            row["Replicate"] = 1
            rows.append(row)
    augmented = pl.DataFrame(
        {
            column: pl.Series(
                column,
                [row.get(column) for row in rows],
                dtype=frame.schema[column],
                strict=False,
            )
            for column in frame.columns
        }
    )
    combined = pl.concat([frame, augmented], how="vertical_relaxed")
    combined = combined.with_columns(
        pl.Series("Std Order", np.arange(1, combined.height + 1)),
        pl.Series("Run Order", np.arange(1, combined.height + 1)),
    )
    result = DataTable(combined, name=f"{table.name} (Augmented)", source=f"Axial augmentation of {table.name}", specs=table.specs, metadata=copy.deepcopy(table.metadata))
    info = result.metadata.get("design")
    if isinstance(info, dict):
        info["alpha"] = alpha
    result.modified = True
    return result
