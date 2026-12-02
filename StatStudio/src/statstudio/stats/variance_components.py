from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Sequence

import numpy as np
import polars as pl
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from statstudio.stats.results import AnalysisResult


def _metric_frame(rows: Sequence[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "Metric": [str(row["Metric"]) for row in rows],
            "Value": pl.Series([row["Value"] for row in rows], dtype=pl.Object),
        }
    )


@dataclass
class _Component:
    name: str
    label: str
    coefficients: dict[str, float]
    ems: str


def variance_components(
    df: pl.DataFrame,
    response: str,
    factors: Sequence[str],
    *,
    design: str = "crossed",
    interaction: bool = True,
    alpha: float = 0.05,
) -> AnalysisResult:
    """General variance-components analysis for balanced random-effects designs.

    Supports one to three random factors in crossed or nested layouts using the
    ANOVA expected-mean-squares method. Negative component estimates are
    reported alongside a zero-truncated variance.
    """
    if response not in df.columns:
        raise KeyError(response)
    factor_names = [str(factor) for factor in factors if str(factor).strip()]
    if not factor_names:
        raise ValueError("Select at least one random factor.")
    if len(factor_names) > 3:
        raise ValueError("At most three random factors are supported.")
    if len(set(factor_names)) != len(factor_names):
        raise ValueError("Random factors must be distinct.")
    if response in factor_names:
        raise ValueError("The response cannot also be a random factor.")
    missing = [name for name in factor_names if name not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {', '.join(missing)}")
    mode = str(design or "crossed").strip().lower()
    if mode not in {"crossed", "nested"}:
        raise ValueError("Design must be 'crossed' or 'nested'.")
    if mode == "nested" and len(factor_names) < 2:
        raise ValueError("Nested designs require at least two random factors.")
    alpha = float(alpha)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    work = df.select(
        [
            pl.col(response).cast(pl.Float64, strict=False).alias("__y__"),
            *[
                pl.col(name).cast(pl.Utf8).alias(f"__f{index}__")
                for index, name in enumerate(factor_names)
            ],
        ]
    ).drop_nulls()
    if work.height < 4:
        raise ValueError("At least four complete observations are required.")
    level_counts = [int(work[f"__f{index}__"].n_unique()) for index in range(len(factor_names))]
    if any(count < 2 for count in level_counts):
        raise ValueError("Each random factor must contain at least two levels.")

    if mode == "crossed":
        interaction = bool(interaction) and len(factor_names) > 1
        info = _crossed_model(work, factor_names, level_counts, interaction)
    else:
        info = _nested_model(work, factor_names)
        interaction = False

    anova_frame = _anova_table(info)
    component_frame, total = _component_table(info, alpha)
    non_total = component_frame.filter(pl.col("Component") != "Total")
    if not non_total.is_empty():
        largest_row = non_total.row(int(non_total["Variance"].arg_max()), named=True)
        largest_label = str(largest_row["Component"])
        largest_pct = float(largest_row["Contribution %"])
    else:
        largest_label = ""
        largest_pct = np.nan
    if total > 0:
        summary = (
            f"Total variance = {total:.6g}. {largest_label} is the largest component "
            f"at {largest_pct:.2f}% of total variation."
        )
    else:
        summary = f"Total variance = {total:.6g}."
    confidence = (1 - alpha) * 100
    design_summary = _metric_frame(
        [
            {"Metric": "Response", "Value": response},
            {"Metric": "Random factors", "Value": ", ".join(factor_names)},
            {"Metric": "Design", "Value": mode.title()},
            {"Metric": "Interaction", "Value": "Included" if interaction else "Not included"},
            {"Metric": "Method", "Value": "ANOVA expected mean squares"},
            {"Metric": "Observations", "Value": info["observations"]},
            {"Metric": "Cells / nested units", "Value": info["cells"]},
            {"Metric": "Replicates per cell", "Value": info["replicates"]},
            {
                "Metric": "Factor levels",
                "Value": ", ".join(
                    f"{name}={count}" for name, count in zip(factor_names, info["levels"], strict=False)
                ),
            },
            {"Metric": "Total variance", "Value": total},
            {"Metric": "Largest component", "Value": largest_label},
        ]
    )
    result = AnalysisResult(
        title=f"Variance Components: {response}",
        analysis_type="variance_components",
        params={
            "response": response,
            "factors": factor_names,
            "design": mode,
            "interaction": bool(interaction),
            "alpha": alpha,
        },
    )
    result.add_table("Design Summary", design_summary)
    result.add_table("ANOVA", anova_frame)
    result.add_table(
        "Variance Components",
        component_frame,
        notes=(
            f"Approximate {confidence:g}% confidence intervals use Satterthwaite degrees of freedom and are shown when the effective degrees of freedom are at least 2. "
            "Negative variance estimates are zero-truncated in Variance and Contribution %; Raw Estimate shows the untruncated ANOVA value."
        ),
    )
    plot_data = component_frame.filter(pl.col("Component") != "Total")
    result.add_plot(
        "components_of_variation",
        {"category": "Component", "value": "Contribution %"},
        title="Components of Variation",
        data=plot_data,
    )
    result.summary = summary
    result.notes = (
        "ANOVA expected-mean-squares variance components assume a balanced, complete random-effects design. "
        f"Confidence intervals are approximate ({confidence:g}%) and are omitted when the effective degrees of freedom are below 2. "
        "Negative estimates are shown as zero variance but retained in Raw Estimate. "
        "For crossed designs without interaction terms, residual variation includes any interaction effects."
    )
    return result


def _crossed_layout(work: pl.DataFrame, count: int) -> dict[str, Any]:
    columns = [f"__f{index}__" for index in range(count)]
    cells = work.group_by(columns).len()
    expected_cells = int(np.prod([work[column].n_unique() for column in columns]))
    if cells.height != expected_cells:
        raise ValueError(
            "The crossed design is unbalanced: some factor combinations are missing. "
            "Supply a complete factorial layout or use a mixed model for unbalanced data."
        )
    values = set(int(value) for value in cells["len"].to_list())
    if len(values) != 1:
        raise ValueError(
            "The crossed design is unbalanced: factor combinations have different replicate counts. "
            "Balance the data or use a mixed model for unbalanced data."
        )
    replicates = values.pop()
    if replicates < 2:
        raise ValueError("At least two replicates per factor combination are required.")
    return {"cells": cells.height, "replicates": replicates}


def _nested_layout(work: pl.DataFrame, count: int) -> dict[str, Any]:
    per_child = work.group_by("__f1__").agg(pl.col("__f0__").n_unique().alias("__n__"))["__n__"]
    if per_child.max() > 1:
        raise ValueError("Nested design requires each second-level factor to belong to exactly one first-level factor.")
    per_parent = work.group_by("__f0__").agg(pl.col("__f1__").n_unique().alias("__n__"))["__n__"]
    if count >= 3:
        per_grandparent = work.group_by("__f2__").agg(
            pl.col("__f0__").n_unique().alias("__a__"),
            pl.col("__f1__").n_unique().alias("__b__"),
        )
        if max(per_grandparent["__a__"].max(), per_grandparent["__b__"].max()) > 1:
            raise ValueError("Nested design requires each third-level factor to belong to exactly one second-level factor.")
    inner = ["__f0__", "__f1__"] if count == 2 else ["__f0__", "__f1__", "__f2__"]
    cells = work.group_by(inner).len()
    values = set(int(value) for value in cells["len"].to_list())
    if len(values) != 1:
        raise ValueError(
            "The nested design is unbalanced: nested units have different replicate counts. "
            "Balance the data or use a mixed model for unbalanced data."
        )
    replicates = values.pop()
    if replicates < 2:
        raise ValueError("At least two replicates per nested unit are required.")
    if per_parent.n_unique() != 1:
        raise ValueError("Nested design requires the same number of second-level factor levels within each first-level factor.")
    levels = [int(work["__f0__"].n_unique()), int(per_parent.to_list()[0])]
    if count >= 3:
        per_mid = work.group_by(["__f0__", "__f1__"]).agg(pl.col("__f2__").n_unique().alias("__n__"))["__n__"]
        if per_mid.n_unique() != 1:
            raise ValueError("Nested design requires the same number of third-level factor levels within each second-level factor.")
        levels.append(int(per_mid.to_list()[0]))
    if any(level < 2 for level in levels):
        raise ValueError("Each nesting level must contain at least two factor levels.")
    return {"cells": cells.height, "replicates": replicates, "levels": levels}


def _crossed_model(
    work: pl.DataFrame,
    factor_names: Sequence[str],
    level_counts: Sequence[int],
    interaction: bool,
) -> dict[str, Any]:
    layout = _crossed_layout(work, len(factor_names))
    count = len(factor_names)
    columns = [f"__f{index}__" for index in range(count)]
    terms: list[tuple[str, str, str]] = []
    for index, column in enumerate(columns):
        terms.append((f"C({column})", chr(65 + index), factor_names[index]))
    if interaction:
        for size in range(2, count + 1):
            for combo in combinations(range(count), size):
                formula_term = ":".join(f"C({columns[index]})" for index in combo)
                canonical = "".join(chr(65 + index) for index in combo)
                display = " × ".join(factor_names[index] for index in combo)
                terms.append((formula_term, canonical, display))
    formula = "__y__ ~ " + " + ".join(term for term, _, _ in terms)
    model = smf.ols(formula, data=work.to_pandas()).fit()
    anova = sm.stats.anova_lm(model, typ=2)
    anova = pl.from_pandas(anova.reset_index().rename(columns={"index": "Source"}))
    mapping = {term: canonical for term, canonical, _ in terms}
    display = {canonical: label for _, canonical, label in terms}
    display["Error"] = "Error"
    ms: dict[str, float] = {}
    dfs: dict[str, int] = {}
    for row in anova.to_dicts():
        canonical = mapping.get(str(row["Source"]), "Error")
        degrees = float(row["df"])
        dfs[canonical] = int(round(degrees))
        ms[canonical] = float(row["sum_sq"]) / degrees if degrees else np.nan
    replicates = int(layout["replicates"])
    a, b, c = (list(level_counts) + [1, 1, 1])[:3]
    components = _crossed_components(factor_names, a, b, c, replicates, interaction)
    tests = _crossed_tests(count, interaction)
    ems = {component.name: component.ems for component in components}
    return {
        "anova": anova,
        "mapping": mapping,
        "display": display,
        "ms": ms,
        "dfs": dfs,
        "components": components,
        "tests": tests,
        "ems": ems,
        "replicates": replicates,
        "levels": list(level_counts),
        "cells": int(layout["cells"]),
        "observations": int(work.height),
    }


def _crossed_components(
    factor_names: Sequence[str],
    a: int,
    b: int,
    c: int,
    n: int,
    interaction: bool,
) -> list[_Component]:
    count = len(factor_names)
    components: list[_Component] = []
    if count == 1:
        components.append(
            _Component(
                "A",
                factor_names[0],
                {"A": 1.0 / n, "Error": -1.0 / n},
                f"σ² + {n} σ²_{factor_names[0]}",
            )
        )
    elif count == 2:
        if interaction:
            components.extend(
                [
                    _Component(
                        "A",
                        factor_names[0],
                        {"A": 1.0 / (b * n), "AB": -1.0 / (b * n)},
                        f"σ² + {n} σ²_AB + {b * n} σ²_{factor_names[0]}",
                    ),
                    _Component(
                        "B",
                        factor_names[1],
                        {"B": 1.0 / (a * n), "AB": -1.0 / (a * n)},
                        f"σ² + {n} σ²_AB + {a * n} σ²_{factor_names[1]}",
                    ),
                    _Component(
                        "AB",
                        f"{factor_names[0]} × {factor_names[1]}",
                        {"AB": 1.0 / n, "Error": -1.0 / n},
                        f"σ² + {n} σ²_AB",
                    ),
                ]
            )
        else:
            components.extend(
                [
                    _Component(
                        "A",
                        factor_names[0],
                        {"A": 1.0 / (b * n), "Error": -1.0 / (b * n)},
                        f"σ² + {b * n} σ²_{factor_names[0]}",
                    ),
                    _Component(
                        "B",
                        factor_names[1],
                        {"B": 1.0 / (a * n), "Error": -1.0 / (a * n)},
                        f"σ² + {a * n} σ²_{factor_names[1]}",
                    ),
                ]
            )
    else:
        if interaction:
            components.extend(
                [
                    _Component(
                        "ABC",
                        " × ".join(factor_names),
                        {"ABC": 1.0 / n, "Error": -1.0 / n},
                        f"σ² + {n} σ²_ABC",
                    ),
                    _Component(
                        "AB",
                        f"{factor_names[0]} × {factor_names[1]}",
                        {"AB": 1.0 / (c * n), "ABC": -1.0 / (c * n)},
                        f"σ² + {n} σ²_ABC + {c * n} σ²_AB",
                    ),
                    _Component(
                        "AC",
                        f"{factor_names[0]} × {factor_names[2]}",
                        {"AC": 1.0 / (b * n), "ABC": -1.0 / (b * n)},
                        f"σ² + {n} σ²_ABC + {b * n} σ²_AC",
                    ),
                    _Component(
                        "BC",
                        f"{factor_names[1]} × {factor_names[2]}",
                        {"BC": 1.0 / (a * n), "ABC": -1.0 / (a * n)},
                        f"σ² + {n} σ²_ABC + {a * n} σ²_BC",
                    ),
                    _Component(
                        "A",
                        factor_names[0],
                        {
                            "A": 1.0 / (b * c * n),
                            "AB": -1.0 / (b * c * n),
                            "AC": -1.0 / (b * c * n),
                            "ABC": 1.0 / (b * c * n),
                        },
                        f"σ² + {n} σ²_ABC + {c * n} σ²_AB + {b * n} σ²_AC + {b * c * n} σ²_{factor_names[0]}",
                    ),
                    _Component(
                        "B",
                        factor_names[1],
                        {
                            "B": 1.0 / (a * c * n),
                            "AB": -1.0 / (a * c * n),
                            "BC": -1.0 / (a * c * n),
                            "ABC": 1.0 / (a * c * n),
                        },
                        f"σ² + {n} σ²_ABC + {c * n} σ²_AB + {a * n} σ²_BC + {a * c * n} σ²_{factor_names[1]}",
                    ),
                    _Component(
                        "C",
                        factor_names[2],
                        {
                            "C": 1.0 / (a * b * n),
                            "AC": -1.0 / (a * b * n),
                            "BC": -1.0 / (a * b * n),
                            "ABC": 1.0 / (a * b * n),
                        },
                        f"σ² + {n} σ²_ABC + {b * n} σ²_AC + {a * n} σ²_BC + {a * b * n} σ²_{factor_names[2]}",
                    ),
                ]
            )
        else:
            components.extend(
                [
                    _Component(
                        "A",
                        factor_names[0],
                        {"A": 1.0 / (b * c * n), "Error": -1.0 / (b * c * n)},
                        f"σ² + {b * c * n} σ²_{factor_names[0]}",
                    ),
                    _Component(
                        "B",
                        factor_names[1],
                        {"B": 1.0 / (a * c * n), "Error": -1.0 / (a * c * n)},
                        f"σ² + {a * c * n} σ²_{factor_names[1]}",
                    ),
                    _Component(
                        "C",
                        factor_names[2],
                        {"C": 1.0 / (a * b * n), "Error": -1.0 / (a * b * n)},
                        f"σ² + {a * b * n} σ²_{factor_names[2]}",
                    ),
                ]
            )
    components.append(_Component("Error", "Error", {"Error": 1.0}, "σ²"))
    return components


def _nested_model(work: pl.DataFrame, factor_names: Sequence[str]) -> dict[str, Any]:
    if len(factor_names) < 2:
        raise ValueError("Nested designs require at least two random factors.")
    layout = _nested_layout(work, len(factor_names))
    count = len(factor_names)
    levels = list(layout["levels"])
    a, b, c = (levels + [1, 1, 1])[:3]
    replicates = int(layout["replicates"])
    grand = float(work["__y__"].mean())
    work = work.with_columns(
        pl.col("__y__").mean().over("__f0__").alias("__mean_a__"),
        pl.col("__y__").mean().over(["__f0__", "__f1__"]).alias("__mean_ab__"),
    )
    means_a = work["__mean_a__"]
    means_ab = work["__mean_ab__"]
    ss_a = float(((means_a - grand) ** 2).sum())
    ss_b = float(((means_ab - means_a) ** 2).sum())
    if count == 3:
        work = work.with_columns(
            pl.col("__y__").mean().over(["__f0__", "__f1__", "__f2__"]).alias("__mean_abc__")
        )
        means_abc = work["__mean_abc__"]
        ss_c = float(((means_abc - means_ab) ** 2).sum())
        ss_error = float(((work["__y__"] - means_abc) ** 2).sum())
        rows = [
            ("A", a - 1, ss_a),
            ("B(A)", a * (b - 1), ss_b),
            ("C(B(A))", a * b * (c - 1), ss_c),
            ("Error", a * b * c * (replicates - 1), ss_error),
        ]
    else:
        ss_error = float(((work["__y__"] - means_ab) ** 2).sum())
        rows = [
            ("A", a - 1, ss_a),
            ("B(A)", a * (b - 1), ss_b),
            ("Error", a * b * (replicates - 1), ss_error),
        ]
    anova = pl.DataFrame(
        {
            "Source": [name for name, _, _ in rows],
            "df": [float(df) for _, df, _ in rows],
            "sum_sq": [ss for _, _, ss in rows],
        }
    )
    mapping = {name: name for name, _, _ in rows}
    display = {"A": factor_names[0], "B(A)": f"{factor_names[1]}({factor_names[0]})", "Error": "Error"}
    if count == 3:
        display["C(B(A))"] = f"{factor_names[2]}({factor_names[1]}({factor_names[0]}))"
    ms = {name: ss / df if df else np.nan for name, df, ss in rows}
    dfs = {name: int(df) for name, df, _ in rows}
    components: list[_Component] = []
    second_label = f"{factor_names[1]}({factor_names[0]})"
    if count == 2:
        components.extend(
            [
                _Component(
                    "A",
                    factor_names[0],
                    {"A": 1.0 / (b * replicates), "B(A)": -1.0 / (b * replicates)},
                    f"σ² + {replicates} σ²_{second_label} + {b * replicates} σ²_{factor_names[0]}",
                ),
                _Component(
                    "B(A)",
                    second_label,
                    {"B(A)": 1.0 / replicates, "Error": -1.0 / replicates},
                    f"σ² + {replicates} σ²_{second_label}",
                ),
            ]
        )
    else:
        third_label = f"{factor_names[2]}({second_label})"
        components.extend(
            [
                _Component(
                    "A",
                    factor_names[0],
                    {"A": 1.0 / (b * c * replicates), "B(A)": -1.0 / (b * c * replicates)},
                    f"σ² + {replicates} σ²_{third_label} + {c * replicates} σ²_{second_label} + {b * c * replicates} σ²_{factor_names[0]}",
                ),
                _Component(
                    "B(A)",
                    second_label,
                    {"B(A)": 1.0 / (c * replicates), "C(B(A))": -1.0 / (c * replicates)},
                    f"σ² + {replicates} σ²_{third_label} + {c * replicates} σ²_{second_label}",
                ),
                _Component(
                    "C(B(A))",
                    third_label,
                    {"C(B(A))": 1.0 / replicates, "Error": -1.0 / replicates},
                    f"σ² + {replicates} σ²_{third_label}",
                ),
            ]
        )
    components.append(_Component("Error", "Error", {"Error": 1.0}, "σ²"))
    tests = _nested_tests(count)
    ems = {component.name: component.ems for component in components}
    return {
        "anova": anova,
        "mapping": mapping,
        "display": display,
        "ms": ms,
        "dfs": dfs,
        "components": components,
        "tests": tests,
        "ems": ems,
        "replicates": replicates,
        "levels": levels,
        "cells": int(layout["cells"]),
        "observations": int(work.height),
    }


def _crossed_tests(count: int, interaction: bool) -> dict[str, dict[str, Any]]:
    if count == 1:
        return {"A": {"numerator": "A", "denominator": {"Error": 1.0}}}
    if count == 2:
        if interaction:
            return {
                "A": {"numerator": "A", "denominator": {"AB": 1.0}},
                "B": {"numerator": "B", "denominator": {"AB": 1.0}},
                "AB": {"numerator": "AB", "denominator": {"Error": 1.0}},
            }
        return {
            "A": {"numerator": "A", "denominator": {"Error": 1.0}},
            "B": {"numerator": "B", "denominator": {"Error": 1.0}},
        }
    if not interaction:
        return {
            "A": {"numerator": "A", "denominator": {"Error": 1.0}},
            "B": {"numerator": "B", "denominator": {"Error": 1.0}},
            "C": {"numerator": "C", "denominator": {"Error": 1.0}},
        }
    return {
        "A": {"numerator": "A", "denominator": {"AB": 1.0, "AC": 1.0, "ABC": -1.0}},
        "B": {"numerator": "B", "denominator": {"AB": 1.0, "BC": 1.0, "ABC": -1.0}},
        "C": {"numerator": "C", "denominator": {"AC": 1.0, "BC": 1.0, "ABC": -1.0}},
        "AB": {"numerator": "AB", "denominator": {"ABC": 1.0}},
        "AC": {"numerator": "AC", "denominator": {"ABC": 1.0}},
        "BC": {"numerator": "BC", "denominator": {"ABC": 1.0}},
        "ABC": {"numerator": "ABC", "denominator": {"Error": 1.0}},
    }


def _nested_tests(count: int) -> dict[str, dict[str, Any]]:
    if count == 2:
        return {
            "A": {"numerator": "A", "denominator": {"B(A)": 1.0}},
            "B(A)": {"numerator": "B(A)", "denominator": {"Error": 1.0}},
        }
    return {
        "A": {"numerator": "A", "denominator": {"B(A)": 1.0}},
        "B(A)": {"numerator": "B(A)", "denominator": {"C(B(A))": 1.0}},
        "C(B(A))": {"numerator": "C(B(A))", "denominator": {"Error": 1.0}},
    }


def _linear_combination(coefficients: dict[str, float], ms: dict[str, float]) -> float:
    return float(sum(value * float(ms.get(source, np.nan)) for source, value in coefficients.items()))


def _satterthwaite(coefficients: dict[str, float], ms: dict[str, float], dfs: dict[str, int]) -> float:
    terms = {source: value * float(ms.get(source, np.nan)) for source, value in coefficients.items()}
    total = float(sum(terms.values()))
    if not np.isfinite(total) or total <= 0:
        return np.nan
    denominator = 0.0
    for source, value in terms.items():
        if not np.isfinite(value) or value == 0:
            continue
        degrees = float(dfs.get(source, 0))
        if degrees <= 0:
            return np.nan
        denominator += value * value / degrees
    if denominator <= 0:
        return np.nan
    return total * total / denominator


def _anova_table(info: dict[str, Any]) -> pl.DataFrame:
    rows = []
    for row in info["anova"].to_dicts():
        canonical = info["mapping"].get(str(row["Source"]), "Error")
        degrees = int(round(float(row["df"])))
        mean_square = float(row["sum_sq"]) / degrees if degrees else np.nan
        f_value = np.nan
        p_value = np.nan
        test = info["tests"].get(canonical)
        if test is not None:
            numerator = float(info["ms"].get(test["numerator"], np.nan))
            denominator = _linear_combination(test["denominator"], info["ms"])
            denominator_df = _satterthwaite(test["denominator"], info["ms"], info["dfs"])
            if np.isfinite(numerator) and np.isfinite(denominator) and denominator > 0:
                f_value = numerator / denominator
                if np.isfinite(denominator_df) and denominator_df > 0:
                    p_value = float(stats.f.sf(f_value, degrees, denominator_df))
        rows.append(
            {
                "Source": info["display"].get(canonical, canonical),
                "df": degrees,
                "Sum Sq": float(row["sum_sq"]),
                "Mean Sq": mean_square,
                "F": f_value,
                "p-value": p_value,
                "Expected MS": info["ems"].get(canonical, ""),
            }
        )
    return pl.DataFrame(rows)


def _component_table(info: dict[str, Any], alpha: float) -> tuple[pl.DataFrame, float]:
    raw_rows: list[dict[str, Any]] = []
    for component in info["components"]:
        raw = _linear_combination(component.coefficients, info["ms"])
        variance = max(0.0, raw)
        degrees = _satterthwaite(component.coefficients, info["ms"], info["dfs"])
        low = 0.0 if raw <= 0 else np.nan
        high = np.nan
        if raw > 0 and np.isfinite(degrees) and degrees >= 2.0:
            low_chi = float(stats.chi2.ppf(1 - alpha / 2, degrees))
            high_chi = float(stats.chi2.ppf(alpha / 2, degrees))
            if low_chi > 0 and high_chi > 0:
                low = degrees * raw / low_chi
                high = degrees * raw / high_chi
        raw_rows.append(
            {
                "Component": component.label,
                "Variance": variance,
                "Raw Estimate": raw,
                "Contribution %": np.nan,
                "Std Dev": math.sqrt(variance),
                "Study Var (6SD)": 6 * math.sqrt(variance),
                "%Study Var": np.nan,
                "CI Low": low,
                "CI High": high,
                "Expected MS": component.ems,
            }
        )
    total = float(sum(row["Variance"] for row in raw_rows))
    for row in raw_rows:
        variance = float(row["Variance"])
        row["Contribution %"] = variance / total * 100 if total > 0 else np.nan
        row["%Study Var"] = math.sqrt(variance / total) * 100 if total > 0 else np.nan
    raw_rows.append(
        {
            "Component": "Total",
            "Variance": total,
            "Raw Estimate": np.nan,
            "Contribution %": 100.0 if total > 0 else np.nan,
            "Std Dev": math.sqrt(total),
            "Study Var (6SD)": 6 * math.sqrt(total),
            "%Study Var": 100.0 if total > 0 else np.nan,
            "CI Low": np.nan,
            "CI High": np.nan,
            "Expected MS": "",
        }
    )
    return pl.DataFrame(raw_rows), total
