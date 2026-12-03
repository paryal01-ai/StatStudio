from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import polars as pl
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest

from statstudio.core import dtypes
from statstudio.stats.common import display_formula, p_stars
from statstudio.stats.results import AnalysisResult


def _q(name: str) -> str:
    return f'Q("{name}")'


def _significance_expr(column: str = "p-value") -> pl.Expr:
    """Vectorised equivalent of :func:`p_stars` for a p-value column."""
    p = pl.col(column)
    return (
        pl.when(p.is_null() | p.is_nan())
        .then(pl.lit(""))
        .when(p < 0.001)
        .then(pl.lit("***"))
        .when(p < 0.01)
        .then(pl.lit("**"))
        .when(p < 0.05)
        .then(pl.lit("*"))
        .otherwise(pl.lit(""))
        .alias("Significance")
    )


def _matches_value(values: pl.Series, target: Any) -> pl.Series:
    if target is None:
        return pl.Series(values.name, [False] * len(values), dtype=pl.Boolean)
    if dtypes.is_numeric(values.dtype) and not isinstance(target, bool):
        try:
            numeric_target = float(target)
        except (TypeError, ValueError):
            numeric_target = None
        if numeric_target is not None and not dtypes.is_missing(numeric_target):
            return values.cast(pl.Float64, strict=False) == numeric_target
    return values.cast(pl.Utf8) == str(target)


def _clean_two_groups(df: pl.DataFrame, value: str, group: str) -> tuple[pl.DataFrame, list[Any]]:
    if value not in df.columns or group not in df.columns:
        raise KeyError("Value or group column not found.")
    frame = (
        df.select([value, group])
        .with_columns(pl.col(value).cast(pl.Float64, strict=False))
        .drop_nulls().drop_nans()
    )
    levels = frame[group].unique(maintain_order=True).to_list()
    if len(levels) < 2:
        raise ValueError("The group column must contain at least two levels.")
    if len(levels) > 2:
        raise ValueError(f"Exactly two group levels are required; found {len(levels)}.")
    return frame, levels


def _group_values(frame: pl.DataFrame, response: str, factor: str) -> list[np.ndarray]:
    levels = frame[factor].unique(maintain_order=True).to_list()
    return [
        frame.filter(pl.col(factor) == level)[response].cast(pl.Float64, strict=False).to_numpy()
        for level in levels
    ]


def _crosstab(frame: pl.DataFrame, row: str, column: str) -> tuple[pl.DataFrame, list[str], np.ndarray]:
    counts = frame.group_by([row, column]).len()
    table = (
        counts.pivot(values="len", index=row, on=column, aggregate_function="sum")
        .fill_null(0)
    )
    try:
        table = table.sort(row)
    except Exception:
        pass
    value_columns = sorted((name for name in table.columns if name != row), key=str)
    table = table.select([row] + value_columns)
    return table, value_columns, table.select(value_columns).to_numpy()


def _mixed_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame()
    columns = list(rows[0].keys())
    data: dict[str, pl.Series] = {}
    for column in columns:
        values = [row.get(column) for row in rows]
        if column == "Value":
            data[column] = pl.Series(column, values, dtype=pl.Object)
        else:
            data[column] = pl.Series(column, values)
    return pl.DataFrame(data)


def one_sample_t_test(df: pl.DataFrame, column: str, mu: float = 0.0, alternative: str = "two-sided") -> AnalysisResult:
    values = df[column].cast(pl.Float64, strict=False).drop_nulls().drop_nans().to_numpy()
    if len(values) < 2:
        raise ValueError("At least two observations are required.")
    statistic, pvalue = stats.ttest_1samp(values, mu, alternative=alternative)
    n = len(values)
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1))
    se = std / math.sqrt(n)
    diff = mean - mu
    result = AnalysisResult(
        title=f"One-Sample t Test: {column}",
        analysis_type="t_test_one",
        params={"column": column, "mu": mu, "alternative": alternative},
    )
    result.add_table(
        "Test",
        pl.DataFrame(
            [
                {
                    "Hypothesized Mean": mu,
                    "Sample Mean": mean,
                    "N": n,
                    "Std Dev": std,
                    "Std Error": se,
                    "Difference": diff,
                    "t": statistic,
                    "df": n - 1,
                    "p-value": pvalue,
                    "Significance": p_stars(pvalue),
                }
            ]
        ),
    )
    result.add_table(
        "Descriptive",
        pl.DataFrame(
            [
                {
                    "N": n,
                    "Mean": mean,
                    "Std Dev": std,
                    "Min": float(np.min(values)),
                    "Median": float(np.median(values)),
                    "Max": float(np.max(values)),
                }
            ]
        ),
    )
    result.add_plot("histogram", {"column": column}, title=f"Distribution of {column}", data=df)
    result.summary = (
        f"Mean {mean:.4g} versus hypothesized {mu:.4g}; difference {diff:.4g}, "
        f"p = {pvalue:.4g}. {_interpret_p(pvalue)}"
    )
    return result


def two_sample_t_test(
    df: pl.DataFrame,
    value: str,
    group: str,
    equal_var: bool = False,
    alternative: str = "two-sided",
) -> AnalysisResult:
    frame, levels = _clean_two_groups(df, value, group)
    first = frame.filter(pl.col(group) == levels[0])[value].to_numpy()
    second = frame.filter(pl.col(group) == levels[1])[value].to_numpy()
    if len(first) < 2 or len(second) < 2:
        raise ValueError("Each group requires at least two observations.")
    statistic, pvalue = stats.ttest_ind(first, second, equal_var=equal_var, alternative=alternative)
    mean1, mean2 = float(np.mean(first)), float(np.mean(second))
    var1, var2 = float(np.var(first, ddof=1)), float(np.var(second, ddof=1))
    n1, n2 = len(first), len(second)
    if equal_var:
        pooled = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
        se = math.sqrt(pooled * (1 / n1 + 1 / n2))
    else:
        se = math.sqrt(var1 / n1 + var2 / n2)
    diff = mean1 - mean2
    df_value = n1 + n2 - 2 if equal_var else (var1 / n1 + var2 / n2) ** 2 / (
        (var1 / n1) ** 2 / (n1 - 1) + (var2 / n2) ** 2 / (n2 - 1)
    )
    pooled_std = math.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / max(1, n1 + n2 - 2))
    cohen_d = diff / pooled_std if pooled_std else np.nan
    table = pl.DataFrame(
        [
            {
                "Group 1": str(levels[0]),
                "N 1": n1,
                "Mean 1": mean1,
                "Std Dev 1": math.sqrt(var1),
                "Group 2": str(levels[1]),
                "N 2": n2,
                "Mean 2": mean2,
                "Std Dev 2": math.sqrt(var2),
                "Difference": diff,
                "Std Error": se,
                "t": statistic,
                "df": df_value,
                "p-value": pvalue,
                "Cohen's d": cohen_d,
                "Significance": p_stars(pvalue),
            }
        ]
    )
    result = AnalysisResult(
        title=f"Two-Sample t Test: {value} by {group}",
        analysis_type="t_test_two",
        params={"value": value, "group": group, "equal_var": equal_var, "alternative": alternative},
    )
    result.add_table("Test", table)
    group_summary = frame.group_by(group).agg(
        pl.len().alias("N"),
        pl.col(value).mean().alias("Mean"),
        pl.col(value).std().alias("Std Dev"),
        pl.col(value).min().alias("Min"),
        pl.col(value).median().alias("Median"),
        pl.col(value).max().alias("Max"),
    ).sort(group)
    result.add_table("Group Summary", group_summary)
    result.add_plot("box", {"column": value, "group": group}, title=f"{value} by {group}", data=df)
    result.summary = (
        f"{levels[0]} mean {mean1:.4g}, {levels[1]} mean {mean2:.4g}; "
        f"difference {diff:.4g}, p = {pvalue:.4g}. {_interpret_p(pvalue)}"
    )
    return result


def paired_t_test(df: pl.DataFrame, column1: str, column2: str, alternative: str = "two-sided") -> AnalysisResult:
    frame = (
        df.select([column1, column2])
        .with_columns([pl.col(column).cast(pl.Float64, strict=False) for column in (column1, column2)])
        .drop_nulls().drop_nans()
    )
    if len(frame) < 2:
        raise ValueError("At least two complete pairs are required.")
    first = frame[column1].to_numpy()
    second = frame[column2].to_numpy()
    statistic, pvalue = stats.ttest_rel(first, second, alternative=alternative)
    n_pairs = len(frame)
    diff = first - second
    result = AnalysisResult(
        title=f"Paired t Test: {column1} vs {column2}",
        analysis_type="t_test_paired",
        params={"column1": column1, "column2": column2, "alternative": alternative},
    )
    result.add_table(
        "Test",
        pl.DataFrame(
            [
                {
                    "N Pairs": n_pairs,
                    "Mean Difference": float(np.mean(diff)),
                    "Std Dev Difference": float(np.std(diff, ddof=1)),
                    "Std Error": float(np.std(diff, ddof=1) / math.sqrt(len(diff))),
                    "t": statistic,
                    "df": len(frame) - 1,
                    "p-value": pvalue,
                    "Significance": p_stars(pvalue),
                }
            ]
        ),
    )
    result.add_plot(
        "scatter",
        {"x": column1, "y": column2, "identity": True},
        title=f"{column1} vs {column2}",
        data=df,
    )
    result.summary = f"Mean paired difference {np.mean(diff):.4g}, p = {pvalue:.4g}. {_interpret_p(pvalue)}"
    return result


def anova_oneway(
    df: pl.DataFrame,
    response: str,
    factor: str,
    *,
    tukey_letters: bool = True,
    alpha: float = 0.05,
) -> AnalysisResult:
    frame = (
        df.select([response, factor])
        .with_columns(pl.col(response).cast(pl.Float64, strict=False))
        .drop_nulls().drop_nans()
    )
    if frame[factor].n_unique() < 2:
        raise ValueError("The factor must contain at least two levels.")
    groups = _group_values(frame, response, factor)
    statistic, pvalue = stats.f_oneway(*groups)
    model = smf.ols(f"{_q(response)} ~ C({_q(factor)})", data=frame.to_pandas()).fit()
    anova = sm.stats.anova_lm(model, typ=2).reset_index().rename(columns={"index": "Source"})
    anova["Source"] = anova["Source"].map(display_formula)
    means = frame.group_by(factor).agg(
        pl.len().alias("N"),
        pl.col(response).mean().alias("Mean"),
        pl.col(response).std().alias("Std Dev"),
        pl.col(response).min().alias("Min"),
        pl.col(response).median().alias("Median"),
        pl.col(response).max().alias("Max"),
    ).sort(factor)
    result = AnalysisResult(
        title=f"One-Way ANOVA: {response} by {factor}",
        analysis_type="anova",
        params={
            "response": response,
            "factor": factor,
            "tukey_letters": bool(tukey_letters),
            "alpha": alpha,
        },
    )
    result.add_table(
        "ANOVA",
        pl.DataFrame(
            [
                {
                    "F": statistic,
                    "p-value": pvalue,
                    "df Between": len(groups) - 1,
                    "df Within": len(frame) - len(groups),
                    "Significance": p_stars(pvalue),
                }
            ]
        ),
    )
    result.add_table("ANOVA Table", pl.from_pandas(anova))
    result.add_plot("box", {"column": response, "group": factor}, title=f"{response} by {factor}", data=df)
    result.summary = f"F = {statistic:.4g}, p = {pvalue:.4g}. {_interpret_p(pvalue)}"
    if tukey_letters:
        try:
            rows = _tukey_rows(frame, response, factor, alpha)
            level_list = means[factor].to_list()
            mean_map = dict(zip(level_list, means["Mean"].to_list(), strict=True))
            letters = _compact_letters(level_list, mean_map, rows, alpha)
            means = means.with_columns(
                pl.Series("Tukey Grouping", [letters[level] for level in level_list])
            )
            result.add_table(
                "Group Means",
                means,
                notes=f"Groups sharing a Tukey HSD letter are not significantly different at alpha {alpha:.3g}.",
            )
            result.add_table("Tukey HSD", pl.DataFrame(rows))
            result.summary += (
                " Tukey HSD letters are shown in Group Means; "
                "groups sharing a letter are not significantly different."
            )
        except Exception as exc:
            result.add_table("Group Means", means)
            result.notes = f"Tukey HSD grouping letters could not be computed: {exc}"
    else:
        result.add_table("Group Means", means)
    return result


def _tukey_rows(
    frame: pl.DataFrame,
    response: str,
    factor: str,
    alpha: float,
) -> list[dict[str, object]]:
    from statsmodels.stats.multicomp import pairwise_tukeyhsd

    outcome = pairwise_tukeyhsd(frame[response].to_numpy(), frame[factor].to_numpy(), alpha=alpha)
    rows: list[dict[str, object]] = []
    for item in outcome.summary().data[1:]:
        rows.append(
            {
                "Group 1": item[0],
                "Group 2": item[1],
                "Mean Difference": float(item[2]),
                "CI Low": float(item[4]),
                "CI High": float(item[5]),
                "p-value": float(item[3]),
                "Adjusted p": float(item[3]),
                "Significant": bool(item[6]),
            }
        )
    return rows


def _letter_label(index: int) -> str:
    label = ""
    value = index + 1
    while value:
        value, remainder = divmod(value - 1, 26)
        label = chr(65 + remainder) + label
    return label


def _compact_letters(
    levels: list[Any],
    means: dict[Any, float],
    rows: list[dict[str, object]],
    alpha: float,
) -> dict[Any, str]:
    def mean_key(level: Any) -> tuple[int, float, str]:
        value = float(means.get(level, np.nan))
        if not math.isfinite(value):
            return (1, 0.0, str(level))
        return (0, -value, str(level))

    ordered = sorted(levels, key=mean_key)
    rank = {level: index for index, level in enumerate(ordered)}
    label_to_level = {str(level): level for level in levels}
    adjacency: dict[Any, set[Any]] = {level: set() for level in levels}
    for row in rows:
        first = label_to_level.get(str(row.get("Group 1")))
        second = label_to_level.get(str(row.get("Group 2")))
        if first is None or second is None or first == second:
            continue
        raw_p = row.get("Adjusted p", row.get("p-value", 1.0))
        try:
            pvalue = float(raw_p)
        except (TypeError, ValueError) as exc:
            raise ValueError("Tukey adjusted p-values must be numeric.") from exc
        if not math.isfinite(pvalue):
            raise ValueError("Tukey adjusted p-values contain non-finite values.")
        if pvalue >= alpha:
            adjacency[first].add(second)
            adjacency[second].add(first)

    cliques: list[tuple[Any, ...]] = []

    def visit(selected: set[Any], candidates: set[Any], excluded: set[Any]) -> None:
        if not candidates and not excluded:
            cliques.append(tuple(sorted(selected, key=lambda level: rank[level])))
            return
        pivot = max(candidates | excluded, key=lambda level: len(candidates & adjacency[level]), default=None)
        options = candidates - adjacency[pivot] if pivot is not None else set(candidates)
        for level in list(options):
            visit(selected | {level}, candidates & adjacency[level], excluded & adjacency[level])
            candidates.remove(level)
            excluded.add(level)

    visit(set(), set(levels), set())
    cliques.sort(key=lambda clique: tuple(rank[level] for level in clique))
    assigned: dict[Any, list[str]] = {level: [] for level in levels}
    for index, clique in enumerate(cliques):
        letter = _letter_label(index)
        for level in clique:
            assigned[level].append(letter)
    return {level: "".join(labels) for level, labels in assigned.items()}


def kruskal_test(df: pl.DataFrame, response: str, factor: str) -> AnalysisResult:
    frame = (
        df.select([response, factor])
        .with_columns(pl.col(response).cast(pl.Float64, strict=False))
        .drop_nulls().drop_nans()
    )
    groups = _group_values(frame, response, factor)
    if len(groups) < 2:
        raise ValueError("The factor must contain at least two levels.")
    statistic, pvalue = stats.kruskal(*groups)
    result = AnalysisResult(
        title=f"Kruskal-Wallis Test: {response} by {factor}",
        analysis_type="kruskal",
        params={"response": response, "factor": factor},
    )
    result.add_table(
        "Test",
        pl.DataFrame(
            [
                {
                    "H": statistic,
                    "df": len(groups) - 1,
                    "p-value": pvalue,
                    "Significance": p_stars(pvalue),
                }
            ]
        ),
    )
    result.add_plot("box", {"column": response, "group": factor}, title=f"{response} by {factor}", data=df)
    result.summary = f"Kruskal-Wallis H = {statistic:.4g}, p = {pvalue:.4g}. {_interpret_p(pvalue)}"
    return result


def mann_whitney_test(df: pl.DataFrame, value: str, group: str, alternative: str = "two-sided") -> AnalysisResult:
    frame, levels = _clean_two_groups(df, value, group)
    first = frame.filter(pl.col(group) == levels[0])[value].to_numpy()
    second = frame.filter(pl.col(group) == levels[1])[value].to_numpy()
    statistic, pvalue = stats.mannwhitneyu(first, second, alternative=alternative)
    result = AnalysisResult(
        title=f"Mann-Whitney U Test: {value} by {group}",
        analysis_type="mann_whitney",
        params={"value": value, "group": group, "alternative": alternative},
    )
    result.add_table(
        "Test",
        pl.DataFrame(
            [
                {
                    "Group 1": str(levels[0]),
                    "N 1": len(first),
                    "Median 1": float(np.median(first)),
                    "Group 2": str(levels[1]),
                    "N 2": len(second),
                    "Median 2": float(np.median(second)),
                    "U": statistic,
                    "p-value": pvalue,
                    "Significance": p_stars(pvalue),
                }
            ]
        ),
    )
    result.add_plot("box", {"column": value, "group": group}, title=f"{value} by {group}", data=df)
    result.summary = f"U = {statistic:.4g}, p = {pvalue:.4g}. {_interpret_p(pvalue)}"
    return result


def wilcoxon_test(df: pl.DataFrame, column1: str, column2: str, alternative: str = "two-sided") -> AnalysisResult:
    frame = (
        df.select([column1, column2])
        .with_columns([pl.col(column).cast(pl.Float64, strict=False) for column in (column1, column2)])
        .drop_nulls().drop_nans()
    )
    if len(frame) < 2:
        raise ValueError("At least two complete pairs are required.")
    first = frame[column1].to_numpy()
    second = frame[column2].to_numpy()
    statistic, pvalue = stats.wilcoxon(first, second, alternative=alternative)
    n_pairs = len(frame)
    n_nonzero = int(np.sum(first != second))
    result = AnalysisResult(
        title=f"Wilcoxon Signed-Rank Test: {column1} vs {column2}",
        analysis_type="wilcoxon",
        params={"column1": column1, "column2": column2, "alternative": alternative},
    )
    result.add_table(
        "Test",
        pl.DataFrame(
            [
                {
                    "N Pairs": n_pairs,
                    "N Nonzero": n_nonzero,
                    "Statistic": statistic,
                    "p-value": pvalue,
                    "Significance": p_stars(pvalue),
                }
            ]
        ),
    )
    result.summary = f"Wilcoxon statistic {statistic:.4g}, p = {pvalue:.4g}. {_interpret_p(pvalue)}"
    return result


def chi_square_test(df: pl.DataFrame, row: str, column: str) -> AnalysisResult:
    frame = df.select([row, column]).drop_nulls().drop_nans()
    table, value_columns, matrix = _crosstab(frame, row, column)
    if table.height < 2 or len(value_columns) < 2:
        raise ValueError("The two columns must each contain at least two levels.")
    chi2, pvalue, dof, expected = stats.chi2_contingency(matrix, correction=False)
    result = AnalysisResult(
        title=f"Chi-Square Test: {row} by {column}",
        analysis_type="chi_square",
        params={"row": row, "column": column},
    )
    result.add_table("Contingency Table", table)
    expected_frame = table.select(row).hstack(pl.DataFrame(expected, schema=value_columns))
    result.add_table("Expected Counts", expected_frame)
    result.add_table(
        "Test",
        pl.DataFrame(
            [
                {
                    "Chi-Square": chi2,
                    "df": dof,
                    "p-value": pvalue,
                    "Min Expected Count": float(expected.min()),
                    "Significance": p_stars(pvalue),
                }
            ]
        ),
    )
    if matrix.shape == (2, 2):
        yates, yates_p, _, _ = stats.chi2_contingency(matrix, correction=True)
        _, fisher_p = stats.fisher_exact(matrix)
        result.add_table(
            "Small-Sample Alternatives",
            pl.DataFrame(
                [
                    {"Test": "Yates-corrected Pearson", "Statistic": yates, "p-value": yates_p, "Significance": p_stars(yates_p)},
                    {"Test": "Fisher Exact", "Statistic": np.nan, "p-value": fisher_p, "Significance": p_stars(fisher_p)},
                ]
            ),
        )
    result.add_plot("mosaic", {"row": row, "column": column}, title=f"{row} by {column}", data=df)
    result.summary = f"Pearson chi-square = {chi2:.4g}, df = {dof}, p = {pvalue:.4g}. {_interpret_p(pvalue)}"
    if expected.min() < 5:
        result.notes = "Some expected counts are below 5; interpret the chi-square approximation cautiously."
    return result


def proportion_test(
    df: pl.DataFrame,
    column: str,
    success: Any,
    null_proportion: float = 0.5,
    group: str | None = None,
) -> AnalysisResult:
    frame = df.select([column] + ([group] if group else [])).drop_nulls().drop_nans()
    mask = _matches_value(frame[column], success)
    count = int(mask.sum())
    nobs = len(frame)
    if nobs == 0:
        raise ValueError("No complete observations.")
    result = AnalysisResult(
        title=f"Proportion Test: {column} = {success}",
        analysis_type="proportion",
        params={"column": column, "success": success, "null_proportion": null_proportion, "group": group},
    )
    if group and group in frame.columns:
        levels = frame[group].unique(maintain_order=True).to_list()
        if len(levels) != 2:
            raise ValueError("The group column must have exactly two levels for a two-sample proportion test.")
        first = frame[group] == levels[0]
        second = frame[group] == levels[1]
        counts = np.array([int((mask & first).sum()), int((mask & second).sum())])
        totals = np.array([int(first.sum()), int(second.sum())])
        statistic, pvalue = proportions_ztest(counts, totals)
        table = pl.DataFrame(
            [
                {
                    "Group 1": str(levels[0]),
                    "Successes 1": int(counts[0]),
                    "N 1": int(totals[0]),
                    "Proportion 1": counts[0] / totals[0],
                    "Group 2": str(levels[1]),
                    "Successes 2": int(counts[1]),
                    "N 2": int(totals[1]),
                    "Proportion 2": counts[1] / totals[1],
                    "z": statistic,
                    "p-value": pvalue,
                    "Significance": p_stars(pvalue),
                }
            ]
        )
        result.add_table("Two-Sample Proportion Test", table)
        result.summary = f"Two-sample z = {statistic:.4g}, p = {pvalue:.4g}. {_interpret_p(pvalue)}"
    else:
        pvalue = stats.binomtest(count, nobs, null_proportion).pvalue
        result.add_table(
            "One-Sample Proportion Test",
            pl.DataFrame(
                [
                    {
                        "Successes": count,
                        "N": nobs,
                        "Proportion": count / nobs,
                        "Null Proportion": null_proportion,
                        "p-value": pvalue,
                        "Significance": p_stars(pvalue),
                    }
                ]
            ),
        )
        result.summary = f"Observed proportion {count / nobs:.4g}, p = {pvalue:.4g}. {_interpret_p(pvalue)}"
    result.add_plot(
        "bar",
        {"x": column, "y": "Count"},
        title=f"Counts of {column}",
        data=frame[column].cast(pl.Utf8).value_counts(sort=True, name="Count"),
    )
    return result


def normality_test(df: pl.DataFrame, column: str) -> AnalysisResult:
    values = df[column].cast(pl.Float64, strict=False).drop_nulls().drop_nans().to_numpy()
    if len(values) < 3:
        raise ValueError("At least three observations are required.")
    rows = []
    if len(values) <= 5000:
        statistic, pvalue = stats.shapiro(values)
        rows.append({"Test": "Shapiro-Wilk", "Statistic": statistic, "p-value": pvalue})
    if len(values) >= 8:
        ad = stats.anderson(values, dist="norm")
        rows.append({"Test": "Anderson-Darling", "Statistic": float(ad.statistic), "p-value": np.nan})
        ordered = np.sort(values)
        n = len(values)
        scores = stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))
        rows.append({"Test": "Ryan-Joiner", "Statistic": float(np.corrcoef(ordered, scores)[0, 1]), "p-value": np.nan})
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1))
    try:
        from statsmodels.stats.diagnostic import lilliefors

        ks_statistic, ks_pvalue = lilliefors(values, dist="norm")
        ks_label = "Kolmogorov-Smirnov (Lilliefors)"
    except Exception:
        ks_statistic, ks_pvalue = stats.kstest(values, "norm", args=(mean, std))
        ks_label = "Kolmogorov-Smirnov"
    rows.append({"Test": ks_label, "Statistic": float(ks_statistic), "p-value": float(ks_pvalue)})
    table = pl.DataFrame(rows)
    table = table.with_columns(_significance_expr())
    result = AnalysisResult(
        title=f"Normality Test: {column}",
        analysis_type="normality",
        params={"column": column},
    )
    result.add_table("Tests", table)
    result.notes = "Anderson-Darling and Ryan-Joiner are reported as statistics; interpret them against distribution-specific critical values rather than a p-value."
    result.add_table(
        "Summary",
        pl.DataFrame([{"N": len(values), "Mean": mean, "Std Dev": std, "Min": float(np.min(values)), "Max": float(np.max(values))}]),
    )
    result.add_plot("histogram", {"column": column, "normal_overlay": True}, title=f"Distribution of {column}", data=df)
    result.add_plot("qq", {"column": column}, title=f"Normal Q-Q Plot: {column}", data=df)
    shapiro = table.filter(pl.col("Test") == "Shapiro-Wilk")
    pvalue = float(shapiro["p-value"][0]) if shapiro.height else float(ks_pvalue)
    result.summary = f"Normality tests for {column}; primary p = {pvalue:.4g}. " + (
        "Evidence against normality." if pvalue < 0.05 else "No strong evidence against normality."
    )
    result.notes = "Anderson-Darling and Ryan-Joiner p-values require simulation or tables; statistics are reported for comparison."
    return result


def _interpret_p(pvalue: float) -> str:
    if pvalue < 0.001:
        return "Highly significant (p < 0.001)."
    if pvalue < 0.01:
        return "Significant at the 1% level."
    if pvalue < 0.05:
        return "Significant at the 5% level."
    return "Not significant at the 5% level."


# ---------------------------------------------------------------------------
# Additional analyses (Fit Y by X, mean comparisons, contingency, post-hoc)
# ---------------------------------------------------------------------------

def levene_test(df: pl.DataFrame, response: str, factor: str) -> AnalysisResult:
    frame = (
        df.select([response, factor])
        .with_columns(pl.col(response).cast(pl.Float64, strict=False))
        .drop_nulls().drop_nans()
    )
    groups = _group_values(frame, response, factor)
    if len(groups) < 2:
        raise ValueError("The factor must contain at least two levels.")
    statistic, pvalue = stats.levene(*groups, center="median")
    result = AnalysisResult(
        title=f"Levene (Brown-Forsythe) Test: {response} by {factor}",
        analysis_type="levene",
        params={"response": response, "factor": factor},
    )
    result.add_table(
        "Homogeneity of Variance",
        pl.DataFrame(
            [
                {
                    "Test": "Brown-Forsythe (median-centered Levene)",
                    "Statistic": statistic,
                    "df1": len(groups) - 1,
                    "df2": len(frame) - len(groups),
                    "p-value": pvalue,
                    "Significance": p_stars(pvalue),
                }
            ]
        ),
    )
    result.summary = (
        f"Equal-variance assumption {'rejected' if pvalue < 0.05 else 'not rejected'} "
        f"(p = {pvalue:.4g})."
    )
    return result


def fit_y_by_x(df: pl.DataFrame, response: str, factor: str, robust: bool = False) -> AnalysisResult:
    """Fit Y by X: regression for continuous X, ANOVA for categorical X."""
    if response not in df.columns or factor not in df.columns:
        raise KeyError("Response or X column missing.")
    numeric_x = dtypes.is_numeric(df.schema[factor]) and not dtypes.is_boolean(df.schema[factor])
    if numeric_x and df[factor].drop_nulls().drop_nans().n_unique() > 10:
        from statstudio.stats import regression

        result = regression.linear_regression(df, response, [factor], interactions=False, robust=robust)
        result.title = f"Fit Y by X: {response} vs {factor} (Simple Regression)"
        result.analysis_type = "fit_y_by_x"
        result.params = {"response": response, "factor": factor, "robust": robust}
        result.add_plot(
            "scatter",
            {"x": factor, "y": response, "smooth": True},
            title=f"{response} vs {factor}",
            data=df,
        )
        if len(result.plots) > 1:
            result.plots.insert(0, result.plots.pop())
        return result
    result = anova_oneway(df, response, factor)
    result.title = f"Fit Y by X: {response} by {factor} (One-Way ANOVA)"
    result.analysis_type = "fit_y_by_x"
    try:
        result.tables.extend(levene_test(df, response, factor).tables)
    except Exception:
        pass
    return result


def two_way_anova(
    df: pl.DataFrame,
    response: str,
    factor1: str,
    factor2: str,
    interaction: bool = True,
    ss_type: int = 2,
) -> AnalysisResult:
    frame = (
        df.select([response, factor1, factor2])
        .with_columns(pl.col(response).cast(pl.Float64, strict=False))
        .drop_nulls().drop_nans()
    )
    if frame[factor1].n_unique() < 2 or frame[factor2].n_unique() < 2:
        raise ValueError("Each factor must contain at least two levels.")
    contrast = ", Sum" if int(ss_type) == 3 else ""
    term1 = f"C({_q(factor1)}{contrast})"
    term2 = f"C({_q(factor2)}{contrast})"
    terms = [term1, term2]
    if interaction:
        terms.append(f"{term1}:{term2}")
    formula = f"{_q(response)} ~ " + " + ".join(terms)
    model = smf.ols(formula, data=frame.to_pandas()).fit()
    anova = sm.stats.anova_lm(model, typ=min(3, max(1, int(ss_type)))).reset_index().rename(columns={"index": "Source"})
    anova["Source"] = anova["Source"].map(display_formula)
    residual_mask = anova["Source"].astype(str).str.contains("Residual", case=False, na=False)
    residual_ss = float(anova.loc[residual_mask, "sum_sq"].sum())
    anova["Partial Eta Squared"] = (anova["sum_sq"] / (anova["sum_sq"] + residual_ss)).where(~residual_mask)
    anova["Significance"] = anova["PR(>F)"].map(p_stars) if "PR(>F)" in anova else ""
    means = frame.group_by([factor1, factor2]).agg(
        pl.len().alias("N"),
        pl.col(response).mean().alias("Mean"),
        pl.col(response).std().alias("Std Dev"),
    ).sort([factor1, factor2])
    result = AnalysisResult(
        title=f"Two-Way ANOVA: {response}",
        analysis_type="two_way_anova",
        params={
            "response": response,
            "factor1": factor1,
            "factor2": factor2,
            "interaction": interaction,
            "formula": formula,
            "ss_type": ss_type,
        },
    )
    result.add_table("ANOVA", pl.from_pandas(anova))
    result.add_table("Cell Means", means)
    result.add_table(
        "Model Metrics",
        _mixed_frame(
            [
                {"Metric": "N", "Value": len(frame)},
                {"Metric": "R-squared", "Value": model.rsquared},
                {"Metric": "Adjusted R-squared", "Value": model.rsquared_adj},
                {"Metric": "F statistic", "Value": model.fvalue},
                {"Metric": "Model p-value", "Value": model.f_pvalue},
                {"Metric": "RMSE", "Value": float(np.sqrt(model.mse_resid))},
            ]
        ),
    )
    result.add_plot(
        "interaction_grouped",
        {"x": factor1, "y": response, "group": factor2},
        title=f"{response} by {factor1} and {factor2}",
        data=frame,
    )
    result.summary = f"Two-way ANOVA for {response}; R² = {model.rsquared:.4f}, model p = {model.f_pvalue:.4g}, N = {len(frame)}."
    return result


def repeated_measures_anova(
    df: pl.DataFrame,
    response: str,
    subject: str,
    within: list[str],
) -> AnalysisResult:
    try:
        from statsmodels.stats.anova import AnovaRM
    except Exception as exc:
        raise ValueError(f"Repeated-measures ANOVA is unavailable: {exc}") from exc
    if not within:
        raise ValueError("Choose at least one within-subject factor.")
    columns = list(dict.fromkeys([response, subject] + within))
    frame = (
        df.select(columns)
        .with_columns(pl.col(response).cast(pl.Float64, strict=False))
        .drop_nulls().drop_nans()
    )
    try:
        model = AnovaRM(frame.to_pandas(), response, subject, within=within).fit()
    except Exception as exc:
        raise ValueError(f"Repeated-measures ANOVA failed: {exc}") from exc
    table = model.anova_table.reset_index().rename(columns={"index": "Effect"})
    if "Pr > F" in table.columns:
        table["Significance"] = table["Pr > F"].map(p_stars)
    result = AnalysisResult(
        title=f"Repeated-Measures ANOVA: {response}",
        analysis_type="repeated_measures_anova",
        params={"response": response, "subject": subject, "within": list(within)},
    )
    result.add_table("Within-Subject Effects", pl.from_pandas(table))
    result.add_table(
        "Design",
        _mixed_frame(
            [
                {"Metric": "Subjects", "Value": frame[subject].n_unique()},
                {"Metric": "Observations", "Value": len(frame)},
                {"Metric": "Within factors", "Value": ", ".join(within)},
            ]
        ),
    )
    result.summary = f"Repeated-measures ANOVA for {response} with {frame[subject].n_unique()} subjects."
    return result


def contingency_table(df: pl.DataFrame, row: str, column: str) -> AnalysisResult:
    frame = df.select([row, column]).drop_nulls().drop_nans()
    table, value_columns, matrix = _crosstab(frame, row, column)
    if table.height < 2 or len(value_columns) < 2:
        raise ValueError("Both columns must contain at least two levels.")
    obs = matrix.astype(float)
    chi2, pvalue, dof, expected = stats.chi2_contingency(obs, correction=False)
    total = float(obs.sum())
    exp = np.asarray(expected, dtype=float)
    std_resid = (obs - exp) / np.sqrt(exp)
    row_totals = obs.sum(axis=1)
    col_totals = obs.sum(axis=0)
    row_pct = obs / row_totals[:, None] * 100
    col_pct = obs / col_totals[None, :] * 100
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(obs > 0, obs * np.log(obs / exp), 0.0)
    g = 2 * float(np.sum(terms))
    min_dim = min(obs.shape) - 1
    cramers_v = float(np.sqrt(chi2 / (total * min_dim))) if total and min_dim else np.nan
    row_values = table[row].to_list()
    rows = []
    for i, row_value in enumerate(row_values):
        for j, column_value in enumerate(value_columns):
            rows.append(
                {
                    row: row_value,
                    column: column_value,
                    "Count": int(obs[i, j]),
                    "Expected": float(exp[i, j]),
                    "Row %": float(row_pct[i, j]),
                    "Column %": float(col_pct[i, j]),
                    "Std Residual": float(std_resid[i, j]),
                }
            )
    detail = pl.DataFrame(rows)
    tests = pl.DataFrame(
        [
            {"Test": "Pearson Chi-Square", "Statistic": chi2, "df": dof, "p-value": pvalue},
            {"Test": "Likelihood-Ratio G", "Statistic": g, "df": dof, "p-value": float(stats.chi2.sf(g, dof)) if g == g else np.nan},
        ]
    )
    tests = tests.with_columns(_significance_expr())
    result = AnalysisResult(
        title=f"Contingency Analysis: {row} by {column}",
        analysis_type="contingency",
        params={"row": row, "column": column},
    )
    result.add_table("Contingency Table", table)
    result.add_table("Cell Details", detail)
    result.add_table("Tests", tests)
    result.add_table(
        "Association",
        pl.DataFrame([{"Cramer's V": cramers_v, "N": int(total), "Min Expected": float(exp.min())}]),
    )
    if matrix.shape == (2, 2):
        _, fisher_p = stats.fisher_exact(matrix)
        result.add_table("Fisher Exact", pl.DataFrame([{"p-value": fisher_p, "Significance": p_stars(fisher_p)}]))
    result.add_plot("mosaic", {"row": row, "column": column}, title=f"{row} by {column}", data=df)
    result.summary = f"Chi-square = {chi2:.4g}, df = {dof}, p = {pvalue:.4g}, Cramer's V = {cramers_v:.3f}. {_interpret_p(pvalue)}"
    return result


def posthoc_test(
    df: pl.DataFrame,
    response: str,
    factor: str,
    method: str = "tukey",
    control: Any | None = None,
    alpha: float = 0.05,
    equal_var: bool = False,
) -> AnalysisResult:
    from itertools import combinations
    from statsmodels.stats.multitest import multipletests

    frame = (
        df.select([response, factor])
        .with_columns(pl.col(response).cast(pl.Float64, strict=False))
        .drop_nulls().drop_nans()
    )
    levels = frame[factor].unique(maintain_order=True).to_list()
    if len(levels) < 2:
        raise ValueError("The factor must contain at least two levels.")
    method = method.lower().replace("_", "-")
    groups = {
        level: frame.filter(pl.col(factor) == level)[response].to_numpy()
        for level in levels
    }
    rows: list[dict[str, object]] = []
    label = ""
    if method in {"tukey", "hsd"}:
        rows = _tukey_rows(frame, response, factor, alpha)
        label = "Tukey HSD"
    elif method in {"dunnett", "control"}:
        baseline = control if control is not None else levels[0]
        others = [level for level in levels if level != baseline]
        control_values = groups[baseline]
        try:
            outcome = stats.dunnett(*[groups[level] for level in others], control=control_values)
            pvalues = np.asarray(outcome.pvalue)
            statistics = np.asarray(outcome.statistic)
        except Exception as exc:
            raise ValueError(f"Dunnett comparisons are unavailable for these data: {exc}") from exc
        adjusted_p = pvalues
        for index, level in enumerate(others):
            mean_diff = float(groups[level].mean() - control_values.mean())
            rows.append({
                "Control": str(baseline),
                "Group": str(level),
                "Mean Difference": mean_diff,
                "Statistic": float(statistics[index]),
                "p-value": float(pvalues[index]),
                "Adjusted p": float(adjusted_p[index]),
                "Significant": bool(adjusted_p[index] < alpha),
            })
        label = f"Dunnett comparisons versus {baseline}"
    elif method in {"hsu", "mcb"}:
        raise ValueError("Hsu MCB is not implemented. Choose Tukey HSD or another supported post-hoc method.")
    elif method == "fisher-lsd":
        pairs = list(combinations(levels, 2))
        total = sum(len(values) for values in groups.values())
        within_df = total - len(levels)
        within_ss = float(sum(np.sum((values - values.mean()) ** 2) for values in groups.values()))
        mse = within_ss / within_df if within_df > 0 else np.nan
        for first_level, second_level in pairs:
            first, second = groups[first_level], groups[second_level]
            n1, n2 = len(first), len(second)
            diff = float(first.mean() - second.mean())
            se = math.sqrt(mse * (1 / n1 + 1 / n2)) if np.isfinite(mse) and mse > 0 else np.nan
            statistic = diff / se if se and np.isfinite(se) else np.nan
            pvalue = float(2 * stats.t.sf(abs(statistic), within_df)) if np.isfinite(statistic) else np.nan
            rows.append({
                "Group 1": str(first_level),
                "Group 2": str(second_level),
                "Mean Difference": diff,
                "Std Error": se,
                "Statistic": statistic,
                "df": within_df,
                "p-value": pvalue,
                "Adjusted p": pvalue,
                "Significant": bool(np.isfinite(pvalue) and pvalue < alpha),
            })
        label = "Fisher LSD"
    elif method in {"games-howell", "tamhane", "bonferroni", "bonf"}:
        pairs = list(combinations(levels, 2))
        raw_p: list[float] = []
        metadata: list[dict[str, object]] = []
        for first_level, second_level in pairs:
            first, second = groups[first_level], groups[second_level]
            statistic, pvalue = stats.ttest_ind(first, second, equal_var=equal_var)
            n1, n2 = len(first), len(second)
            diff = float(first.mean() - second.mean())
            row = {
                "Group 1": str(first_level),
                "Group 2": str(second_level),
                "Mean Difference": diff,
                "Statistic": float(statistic),
                "p-value": float(pvalue),
            }
            if method in {"games-howell", "tamhane"}:
                var1, var2 = float(first.var(ddof=1)), float(second.var(ddof=1))
                se = math.sqrt(var1 / n1 + var2 / n2)
                df_value = (var1 / n1 + var2 / n2) ** 2 / (
                    (var1 / n1) ** 2 / max(1, n1 - 1) + (var2 / n2) ** 2 / max(1, n2 - 1)
                ) if se else 1
                if method == "games-howell":
                    q_value = abs(diff) / se * math.sqrt(2) if se else np.nan
                    p_adjusted = float(stats.studentized_range.sf(q_value, len(levels), df_value)) if np.isfinite(q_value) else np.nan
                else:
                    raw = float(2 * stats.t.sf(abs(statistic), df_value)) if np.isfinite(df_value) else np.nan
                    p_adjusted = float(1 - (1 - raw) ** max(1, len(pairs))) if np.isfinite(raw) else np.nan
                row["df"] = df_value
                row["Adjusted p"] = p_adjusted
                row["Significant"] = bool(p_adjusted < alpha)
                raw_p.append(p_adjusted)
            else:
                raw_p.append(float(pvalue))
            metadata.append(row)
        if method in {"bonferroni", "bonf"}:
            adjusted = multipletests(raw_p, alpha=alpha, method="bonferroni")[1]
        else:
            adjusted = raw_p
        for row, pvalue in zip(metadata, adjusted):
            row["Adjusted p"] = float(pvalue)
            row["Significant"] = bool(pvalue < alpha)
        rows = metadata
        label = {
            "games-howell": "Games-Howell",
            "tamhane": "Tamhane T2 (Welch + Sidak)",
            "fisher-lsd": "Fisher LSD (unadjusted)",
            "bonferroni": "Bonferroni-adjusted pairwise t tests",
            "bonf": "Bonferroni-adjusted pairwise t tests",
        }[method]
    elif method == "newman-keuls":
        rows, label = _newman_keuls(levels, groups, alpha)
    elif method == "dunn":
        rows, label = _dunn_test(levels, groups, alpha)
    elif method == "steel-dwass":
        rows, label = _steel_dwass_test(levels, groups, alpha)
    else:
        raise ValueError(f"Unknown post-hoc method: {method}")
    result = AnalysisResult(
        title=f"Post-Hoc Comparisons: {response} by {factor}",
        analysis_type="posthoc",
        params={"response": response, "factor": factor, "method": method, "control": control, "alpha": alpha, "equal_var": equal_var},
    )
    result.add_table(label, pl.DataFrame(rows))
    result.summary = f"{label} across {len(levels)} levels of {factor} at alpha {alpha}."
    if method in {"tukey", "hsd"}:
        try:
            means = frame.group_by(factor).agg(
                pl.len().alias("N"),
                pl.col(response).mean().alias("Mean"),
            )
            level_list = means[factor].to_list()
            mean_map = dict(zip(level_list, means["Mean"].to_list(), strict=True))
            letters = _compact_letters(level_list, mean_map, rows, alpha)
            means = means.with_columns(
                pl.Series("Tukey Grouping", [letters[level] for level in level_list])
            )
            means = means.sort("Mean", descending=True)
            result.add_table(
                "Tukey Grouping",
                means,
                notes=f"Groups sharing a Tukey HSD letter are not significantly different at alpha {alpha:.3g}.",
            )
            result.summary += " Groups sharing a letter are not significantly different."
        except Exception as exc:
            result.notes = f"Tukey HSD grouping letters could not be computed: {exc}"
    result.add_plot("box", {"column": response, "group": factor}, title=f"{response} by {factor}", data=df)
    return result


def _newman_keuls(levels: list[Any], groups: dict[Any, np.ndarray], alpha: float) -> tuple[list[dict[str, object]], str]:
    from itertools import combinations

    k = len(levels)
    all_values = np.concatenate([groups[level] for level in levels])
    n_total = len(all_values)
    df_error = n_total - k
    if df_error <= 0:
        raise ValueError("Not enough observations for Newman-Keuls.")
    grand = float(all_values.mean())
    ss_between = sum(len(groups[level]) * (float(groups[level].mean()) - grand) ** 2 for level in levels)
    ss_within = sum(float(((groups[level] - groups[level].mean()) ** 2).sum()) for level in levels)
    mse = ss_within / df_error
    del ss_between
    if not np.isfinite(mse) or mse <= 0:
        raise ValueError("Within-group variance is zero; Newman-Keuls cannot be computed.")
    ordered = sorted(levels, key=lambda level: float(groups[level].mean()))
    rank_of = {level: index for index, level in enumerate(ordered)}
    pairs = list(combinations(levels, 2))
    info: dict[tuple[Any, Any], dict[str, object]] = {}
    for first_level, second_level in pairs:
        first, second = groups[first_level], groups[second_level]
        n1, n2 = len(first), len(second)
        diff = float(first.mean() - second.mean())
        span = abs(rank_of[first_level] - rank_of[second_level]) + 1
        se = math.sqrt(mse / 2.0 * (1.0 / n1 + 1.0 / n2))
        q_value = abs(diff) / se if se else np.nan
        pvalue = float(stats.studentized_range.sf(q_value, span, df_error)) if np.isfinite(q_value) else np.nan
        key = (first_level, second_level)
        info[key] = {
            "Group 1": str(first_level),
            "Group 2": str(second_level),
            "Mean Difference": diff,
            "Range": int(span),
            "q": float(q_value) if np.isfinite(q_value) else np.nan,
            "p-value": pvalue,
            "Adjusted p": pvalue,
            "_span": span,
        }
    significant: dict[tuple[Any, Any], bool] = {}
    for span in range(k, 1, -1):
        for start in range(0, k - span + 1):
            end = start + span - 1
            left, right = ordered[start], ordered[end]
            key = (left, right) if (left, right) in info else (right, left)
            entry = info[key]
            decision = bool(entry["p-value"] < alpha)
            if decision:
                for wider in range(span + 1, k + 1):
                    for outer in range(0, k - wider + 1):
                        inner_end = outer + wider - 1
                        if outer <= start and end <= inner_end:
                            enclosing = (ordered[outer], ordered[inner_end])
                            enclosing = enclosing if enclosing in significant else (enclosing[1], enclosing[0])
                            if not significant.get(enclosing, True):
                                decision = False
                                break
                    if not decision:
                        break
            significant[key] = decision
    rows: list[dict[str, object]] = []
    for first_level, second_level in pairs:
        entry = dict(info[(first_level, second_level)])
        entry.pop("_span", None)
        entry["Significant"] = bool(significant.get((first_level, second_level), False))
        rows.append(entry)
    return rows, "Newman-Keuls (studentized range, step-down)"


def _dunn_test(levels: list[Any], groups: dict[Any, np.ndarray], alpha: float) -> tuple[list[dict[str, object]], str]:
    from itertools import combinations
    from statsmodels.stats.multitest import multipletests

    combined = np.concatenate([groups[level] for level in levels])
    n = len(combined)
    if n < 3:
        raise ValueError("At least three observations are required for Dunn's test.")
    ranks = stats.rankdata(combined, method="average")
    position = 0
    rank_sums: dict[Any, float] = {}
    for level in levels:
        size = len(groups[level])
        rank_sums[level] = float(ranks[position:position + size].sum())
        position += size
    counts = {level: len(groups[level]) for level in levels}
    mean_ranks = {level: rank_sums[level] / counts[level] for level in levels}
    tie_counts = np.unique(ranks, return_counts=True)[1]
    tie_sum = float(np.sum(tie_counts ** 3 - tie_counts)) / (12.0 * (n - 1.0))
    variance_term = n * (n + 1.0) / 12.0 - tie_sum
    pairs = list(combinations(levels, 2))
    raw_p: list[float] = []
    rows: list[dict[str, object]] = []
    for first_level, second_level in pairs:
        diff = mean_ranks[first_level] - mean_ranks[second_level]
        scale = math.sqrt(variance_term * (1.0 / counts[first_level] + 1.0 / counts[second_level]))
        z_value = diff / scale if scale else np.nan
        pvalue = float(2.0 * stats.norm.sf(abs(z_value))) if np.isfinite(z_value) else np.nan
        raw_p.append(pvalue)
        rows.append({
            "Group 1": str(first_level),
            "Group 2": str(second_level),
            "Mean Rank Difference": float(diff),
            "z": float(z_value) if np.isfinite(z_value) else np.nan,
            "p-value": pvalue,
        })
    adjusted = multipletests(raw_p, alpha=alpha, method="bonferroni")[1]
    for row, pvalue in zip(rows, adjusted):
        row["Adjusted p"] = float(pvalue)
        row["Significant"] = bool(pvalue < alpha)
    return rows, "Dunn (rank-sum, Bonferroni)"


def _steel_dwass_test(levels: list[Any], groups: dict[Any, np.ndarray], alpha: float) -> tuple[list[dict[str, object]], str]:
    from itertools import combinations

    k = len(levels)
    pairs = list(combinations(levels, 2))
    rows: list[dict[str, object]] = []
    for first_level, second_level in pairs:
        first, second = groups[first_level], groups[second_level]
        n_first, n_second = len(first), len(second)
        combined = np.concatenate([first, second])
        ranks = stats.rankdata(combined, method="average")
        rank_sum_first = float(ranks[:n_first].sum())
        rank_sum_second = float(ranks[n_first:].sum())
        u_first = n_first * n_second + n_first * (n_first + 1) / 2.0 - rank_sum_first
        u_second = n_first * n_second + n_second * (n_second + 1) / 2.0 - rank_sum_second
        u_min = min(u_first, u_second)
        total = n_first + n_second
        tie_counts = np.unique(ranks, return_counts=True)[1]
        ties = float(np.sum(tie_counts ** 3 - tie_counts)) / 12.0
        variance = (n_first * n_second / (total * (total - 1.0))) * ((total ** 3 - total) / 12.0 - ties)
        statistic = math.sqrt(2.0) * (u_min - n_first * n_second / 2.0) / math.sqrt(variance) if variance > 0 else np.nan
        pvalue = float(stats.studentized_range.sf(abs(statistic), k, np.inf)) if np.isfinite(statistic) else np.nan
        rows.append({
            "Group 1": str(first_level),
            "Group 2": str(second_level),
            "Median Difference": float(np.median(first) - np.median(second)),
            "U": float(u_min),
            "Statistic": float(statistic) if np.isfinite(statistic) else np.nan,
            "p-value": pvalue,
            "Adjusted p": pvalue,
            "Significant": bool(pvalue < alpha),
        })
    return rows, "Steel-Dwass (DSCF, studentized range)"


def sign_test(df: pl.DataFrame, column: str, hypothesized_median: float = 0.0, alternative: str = "two-sided") -> AnalysisResult:
    values = df[column].cast(pl.Float64, strict=False).drop_nulls().drop_nans().to_numpy()
    above = int(np.sum(values > hypothesized_median))
    below = int(np.sum(values < hypothesized_median))
    n = above + below
    if n == 0:
        raise ValueError("All observations equal the hypothesized median.")
    if alternative == "greater":
        pvalue = float(stats.binom.sf(above - 1, n, 0.5))
    elif alternative == "less":
        pvalue = float(stats.binom.cdf(above, n, 0.5))
    else:
        pvalue = float(min(1.0, 2 * min(stats.binom.cdf(min(above, below), n, 0.5), stats.binom.sf(max(above, below) - 1, n, 0.5))))
    result = AnalysisResult(title=f"Sign Test: {column}", analysis_type="sign_test", params={"column": column, "hypothesized_median": hypothesized_median, "alternative": alternative})
    result.add_table("Test", pl.DataFrame([{"Above": above, "Below": below, "N": n, "p-value": pvalue, "Significance": p_stars(pvalue)}]))
    result.summary = f"Sign test p = {pvalue:.4g}. {_interpret_p(pvalue)}"
    return result


def one_sample_wilcoxon(df: pl.DataFrame, column: str, hypothesized_median: float = 0.0, alternative: str = "two-sided") -> AnalysisResult:
    values = df[column].cast(pl.Float64, strict=False).drop_nulls().drop_nans().to_numpy()
    statistic, pvalue = stats.wilcoxon(values - hypothesized_median, alternative=alternative)
    result = AnalysisResult(title=f"One-Sample Wilcoxon: {column}", analysis_type="one_sample_wilcoxon", params={"column": column, "hypothesized_median": hypothesized_median, "alternative": alternative})
    result.add_table("Test", pl.DataFrame([{"N": len(values), "Statistic": statistic, "p-value": pvalue, "Significance": p_stars(pvalue)}]))
    result.summary = f"Wilcoxon statistic {statistic:.4g}, p = {pvalue:.4g}. {_interpret_p(pvalue)}"
    return result


def mood_median_test(df: pl.DataFrame, response: str, factor: str) -> AnalysisResult:
    frame = (
        df.select([response, factor])
        .with_columns(pl.col(response).cast(pl.Float64, strict=False))
        .drop_nulls().drop_nans()
    )
    levels = frame[factor].unique().sort().to_list()
    groups = [
        frame.filter(pl.col(factor) == level)[response].to_numpy()
        for level in levels
    ]
    if len(groups) < 2:
        raise ValueError("The factor must contain at least two levels.")
    combined = np.concatenate(groups)
    grand_median = float(np.median(combined))
    above = np.array([np.sum(group > grand_median) for group in groups])
    below = np.array([np.sum(group < grand_median) for group in groups])
    table = pl.DataFrame({factor: levels, "Above": above, "Below": below})
    statistic, pvalue, dof, _ = stats.chi2_contingency(np.column_stack([above, below]), correction=False)
    result = AnalysisResult(title=f"Mood's Median Test: {response} by {factor}", analysis_type="mood_median", params={"response": response, "factor": factor})
    result.add_table("Counts", table)
    result.add_table("Test", pl.DataFrame([{"Grand Median": grand_median, "Chi-Square": statistic, "df": dof, "p-value": pvalue, "Significance": p_stars(pvalue)}]))
    result.summary = f"Mood's median chi-square = {statistic:.4g}, p = {pvalue:.4g}. {_interpret_p(pvalue)}"
    return result


def friedman_test(df: pl.DataFrame, columns: Sequence[str]) -> AnalysisResult:
    columns = [c for c in columns if c in df.columns]
    if len(columns) < 3:
        raise ValueError("Friedman test requires at least three related columns.")
    frame = (
        df.select(columns)
        .with_columns([pl.col(column).cast(pl.Float64, strict=False) for column in columns])
        .drop_nulls().drop_nans()
    )
    statistic, pvalue = stats.friedmanchisquare(*[frame[c].to_numpy() for c in columns])
    result = AnalysisResult(title="Friedman Test", analysis_type="friedman", params={"columns": list(columns)})
    result.add_table("Test", pl.DataFrame([{"N Blocks": len(frame), "Statistic": statistic, "df": len(columns) - 1, "p-value": pvalue, "Significance": p_stars(pvalue)}]))
    result.summary = f"Friedman chi-square = {statistic:.4g}, p = {pvalue:.4g}. {_interpret_p(pvalue)}"
    return result


def runs_test(df: pl.DataFrame, column: str) -> AnalysisResult:
    values = df[column].cast(pl.Float64, strict=False).drop_nulls().drop_nans().to_numpy()
    if len(values) < 3:
        raise ValueError("At least three observations are required.")
    median = float(np.median(values))
    signs = values > median
    signs = signs[values != median]
    if len(signs) < 3:
        raise ValueError("Too many values equal the median.")
    runs = 1 + int(np.sum(signs[1:] != signs[:-1]))
    n1 = int(np.sum(signs))
    n2 = int(len(signs) - n1)
    mean = 2 * n1 * n2 / (n1 + n2) + 1
    variance = 2 * n1 * n2 * (2 * n1 * n2 - n1 - n2) / ((n1 + n2) ** 2 * (n1 + n2 - 1))
    z_value = (runs - mean) / math.sqrt(variance) if variance > 0 else np.nan
    pvalue = float(2 * stats.norm.sf(abs(z_value))) if np.isfinite(z_value) else np.nan
    result = AnalysisResult(title=f"Runs Test: {column}", analysis_type="runs_test", params={"column": column})
    result.add_table("Test", pl.DataFrame([{"Runs": runs, "Above Median": n1, "Below Median": n2, "Z": z_value, "p-value": pvalue, "Significance": p_stars(pvalue)}]))
    result.summary = f"Runs = {runs}, Z = {z_value:.4g}, p = {pvalue:.4g}. {_interpret_p(pvalue)}"
    return result


def equivalence_test(
    df: pl.DataFrame,
    value: str,
    group: str,
    margin: float,
    alpha: float = 0.05,
) -> AnalysisResult:
    if margin <= 0:
        raise ValueError("Equivalence margin must be positive.")
    try:
        margin = float(margin)
        alpha = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError("Equivalence margin and alpha must be numeric.") from exc
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError("Equivalence margin must be positive.")
    if not math.isfinite(alpha) or not (0 < alpha < 1):
        raise ValueError("Alpha must be between 0 and 1.")
    frame, levels = _clean_two_groups(df, value, group)
    first = frame.filter(pl.col(group) == levels[0])[value].to_numpy()
    second = frame.filter(pl.col(group) == levels[1])[value].to_numpy()
    first = first[np.isfinite(first)]
    second = second[np.isfinite(second)]
    diff = float(np.mean(first) - np.mean(second))
    se = math.sqrt(np.var(first, ddof=1) / len(first) + np.var(second, ddof=1) / len(second))
    df_value = (np.var(first, ddof=1) / len(first) + np.var(second, ddof=1) / len(second)) ** 2 / (
        (np.var(first, ddof=1) / len(first)) ** 2 / max(1, len(first) - 1)
        + (np.var(second, ddof=1) / len(second)) ** 2 / max(1, len(second) - 1)
    )
    critical = float(stats.t.ppf(1 - alpha, df_value))
    lower = diff - critical * se
    upper = diff + critical * se
    p_lower = float(stats.t.sf((diff + margin) / se, df_value)) if se else np.nan
    p_upper = float(stats.t.cdf((diff - margin) / se, df_value)) if se else np.nan
    pvalue = max(p_lower, p_upper) if np.isfinite(p_lower) and np.isfinite(p_upper) else np.nan
    result = AnalysisResult(title=f"Equivalence Test: {value} by {group}", analysis_type="equivalence", params={"value": value, "group": group, "margin": margin, "alpha": alpha})
    result.add_table("TOST", pl.DataFrame([{
        "Group 1": str(levels[0]),
        "Group 2": str(levels[1]),
        "Difference": diff,
        "Margin": margin,
        "Lower CI": lower,
        "Upper CI": upper,
        "p-value": pvalue,
        "Equivalent": bool(np.isfinite(pvalue) and pvalue < alpha and lower > -margin and upper < margin),
    }]))
    confidence = 100.0 * (1.0 - 2.0 * alpha)
    result.summary = f"TOST difference {diff:.4g}; {confidence:g}% CI [{lower:.4g}, {upper:.4g}], p = {pvalue:.4g}."
    return result
