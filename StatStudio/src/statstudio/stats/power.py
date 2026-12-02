from __future__ import annotations

import numpy as np
import polars as pl
from statsmodels.stats.power import FTestAnovaPower, NormalIndPower, TTestIndPower
from statsmodels.stats.proportion import proportion_effectsize

from statstudio.stats.results import AnalysisResult


def _validate_alpha(alpha: float) -> None:
    if not 0 < alpha < 1:
        raise ValueError("Alpha must be between 0 and 1.")


def _validate_alpha_power(alpha: float, power: float) -> None:
    _validate_alpha(alpha)
    if not 0 < power < 1:
        raise ValueError("Power must be between 0 and 1.")


def _validate_ratio(ratio: float) -> None:
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("Allocation ratio must be a positive finite number.")


def sample_size_t_test(effect_size: float = 0.5, alpha: float = 0.05, power: float = 0.8, ratio: float = 1.0) -> AnalysisResult:
    if effect_size <= 0:
        raise ValueError("Effect size must be positive.")
    _validate_alpha_power(alpha, power)
    _validate_ratio(ratio)
    solver = TTestIndPower()
    n1 = solver.solve_power(effect_size=effect_size, alpha=alpha, power=power, ratio=ratio, alternative="two-sided")
    n1 = int(np.ceil(n1))
    n2 = int(np.ceil(n1 * ratio))
    result = AnalysisResult(title="Sample Size for Two-Sample t Test", analysis_type="power_t_sample_size", params={"effect_size": effect_size, "alpha": alpha, "power": power, "ratio": ratio})
    result.add_table(
        "Sample Size",
        pl.DataFrame(
            [
                {
                    "Effect Size (Cohen's d)": effect_size,
                    "Alpha": alpha,
                    "Power": power,
                    "Allocation Ratio": ratio,
                    "N Group 1": n1,
                    "N Group 2": n2,
                    "Total N": n1 + n2,
                }
            ]
        ),
    )
    result.summary = f"Requires {n1} and {n2} observations for {power:.0%} power at alpha {alpha}."
    return result


def power_t_test(effect_size: float, nobs1: int, alpha: float = 0.05, ratio: float = 1.0) -> AnalysisResult:
    if effect_size <= 0:
        raise ValueError("Effect size must be positive.")
    if nobs1 < 2:
        raise ValueError("At least two observations are required in the first group.")
    _validate_alpha(alpha)
    _validate_ratio(ratio)
    solver = TTestIndPower()
    power = solver.power(effect_size=effect_size, nobs1=nobs1, alpha=alpha, ratio=ratio, alternative="two-sided")
    result = AnalysisResult(title="Power for Two-Sample t Test", analysis_type="power_t", params={"effect_size": effect_size, "nobs1": nobs1, "alpha": alpha, "ratio": ratio})
    result.add_table(
        "Power",
        pl.DataFrame(
            [
                {
                    "Effect Size": effect_size,
                    "N Group 1": nobs1,
                    "N Group 2": int(np.ceil(nobs1 * ratio)),
                    "Alpha": alpha,
                    "Power": power,
                }
            ]
        ),
    )
    result.summary = f"Power = {power:.3f}."
    return result


def sample_size_proportion(
    baseline: float,
    alternative: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
) -> AnalysisResult:
    if not (0 < baseline < 1 and 0 < alternative < 1):
        raise ValueError("Proportions must be between 0 and 1.")
    _validate_alpha_power(alpha, power)
    _validate_ratio(ratio)
    effect = proportion_effectsize(alternative, baseline)
    solver = NormalIndPower()
    n1 = int(np.ceil(solver.solve_power(effect_size=effect, alpha=alpha, power=power, ratio=ratio, alternative="two-sided")))
    n2 = int(np.ceil(n1 * ratio))
    result = AnalysisResult(title="Sample Size for Two Proportions", analysis_type="power_proportion", params={"baseline": baseline, "alternative": alternative, "alpha": alpha, "power": power, "ratio": ratio})
    result.add_table(
        "Sample Size",
        pl.DataFrame(
            [
                {
                    "Baseline Proportion": baseline,
                    "Alternative Proportion": alternative,
                    "Effect Size (h)": effect,
                    "Alpha": alpha,
                    "Power": power,
                    "N Group 1": n1,
                    "N Group 2": n2,
                    "Total N": n1 + n2,
                }
            ]
        ),
    )
    result.summary = f"Requires {n1} and {n2} observations for {power:.0%} power."
    return result


def sample_size_anova(effect_size: float = 0.25, groups: int = 3, alpha: float = 0.05, power: float = 0.8) -> AnalysisResult:
    if groups < 2:
        raise ValueError("At least two groups are required.")
    if effect_size <= 0:
        raise ValueError("Effect size must be positive.")
    _validate_alpha_power(alpha, power)
    solver = FTestAnovaPower()
    total = int(np.ceil(solver.solve_power(effect_size=effect_size, alpha=alpha, power=power, k_groups=groups)))
    per_group = int(np.ceil(total / groups))
    result = AnalysisResult(title="Sample Size for One-Way ANOVA", analysis_type="power_anova", params={"effect_size": effect_size, "groups": groups, "alpha": alpha, "power": power})
    result.add_table(
        "Sample Size",
        pl.DataFrame(
            [
                {
                    "Effect Size (f)": effect_size,
                    "Groups": groups,
                    "Alpha": alpha,
                    "Power": power,
                    "N per Group": per_group,
                    "Total N": per_group * groups,
                }
            ]
        ),
    )
    result.summary = f"Requires {per_group} observations per group ({per_group * groups} total)."
    return result


def sample_size_paired_t(effect_size: float = 0.5, alpha: float = 0.05, power: float = 0.8) -> AnalysisResult:
    if effect_size <= 0:
        raise ValueError("Effect size must be positive.")
    _validate_alpha_power(alpha, power)
    from statsmodels.stats.power import TTestPower

    n = int(np.ceil(TTestPower().solve_power(effect_size=effect_size, alpha=alpha, power=power, alternative="two-sided")))
    result = AnalysisResult(title="Sample Size for Paired t Test", analysis_type="power_paired_t", params={"effect_size": effect_size, "alpha": alpha, "power": power})
    result.add_table("Sample Size", pl.DataFrame([{"Effect Size (dz)": effect_size, "Alpha": alpha, "Power": power, "Pairs": n, "Total Observations": 2 * n}]))
    result.summary = f"Requires {n} pairs ({2 * n} observations)."
    return result


def sample_size_equivalence(
    difference: float = 0.2,
    margin: float = 0.5,
    standard_deviation: float = 1.0,
    alpha: float = 0.05,
    power: float = 0.8,
) -> AnalysisResult:
    if margin <= 0 or standard_deviation <= 0:
        raise ValueError("Margin and standard deviation must be positive.")
    _validate_alpha_power(alpha, power)
    from scipy import stats as scipy_stats

    z_alpha = scipy_stats.norm.ppf(1 - alpha)
    z_power = scipy_stats.norm.ppf(power)
    effect = (margin - abs(difference)) / standard_deviation
    if effect <= 0:
        raise ValueError("The equivalence margin must exceed the absolute difference.")
    n = int(np.ceil(2 * ((z_alpha + z_power) / effect) ** 2))
    result = AnalysisResult(title="Sample Size for Equivalence Test", analysis_type="power_equivalence", params={"difference": difference, "margin": margin, "standard_deviation": standard_deviation, "alpha": alpha, "power": power})
    result.add_table("Sample Size", pl.DataFrame([{"Difference": difference, "Margin": margin, "Std Dev": standard_deviation, "Alpha": alpha, "Power": power, "N per Group": n, "Total N": 2 * n}]))
    result.summary = f"Requires {n} observations per group."
    return result


def sample_size_variance(
    ratio: float = 2.0,
    alpha: float = 0.05,
    power: float = 0.8,
) -> AnalysisResult:
    if not np.isfinite(ratio) or ratio <= 1:
        raise ValueError("Variance ratio must be greater than 1.")
    _validate_alpha_power(alpha, power)
    from scipy import stats as scipy_stats

    target_power = 0
    n = 2
    while target_power < power and n < 1_000_000:
        n += 1
        chi_alpha = scipy_stats.chi2.ppf(1 - alpha, n - 1)
        target_power = float(scipy_stats.chi2.sf(chi_alpha / ratio, n - 1))
    result = AnalysisResult(title="Sample Size for One Variance", analysis_type="power_variance", params={"ratio": ratio, "alpha": alpha, "power": power})
    result.add_table("Sample Size", pl.DataFrame([{"Variance Ratio": ratio, "Alpha": alpha, "Power": power, "N": n}]))
    result.summary = f"Requires {n} observations to detect a variance ratio of {ratio:g}."
    return result


def power_curve(
    effect_size: float = 0.5,
    alpha: float = 0.05,
    max_n: int = 100,
    ratio: float = 1.0,
) -> AnalysisResult:
    if effect_size <= 0:
        raise ValueError("Effect size must be positive.")
    _validate_alpha(alpha)
    _validate_ratio(ratio)
    if max_n < 2:
        raise ValueError("Maximum sample size must be at least 2.")
    from statsmodels.stats.power import TTestIndPower

    sample_sizes = np.arange(2, max(3, max_n + 1))
    solver = TTestIndPower()
    powers = [float(solver.power(effect_size=effect_size, nobs1=int(n), alpha=alpha, ratio=ratio, alternative="two-sided")) for n in sample_sizes]
    table = pl.DataFrame({"N per Group": sample_sizes, "Power": powers})
    result = AnalysisResult(title="Power Curve: Two-Sample t Test", analysis_type="power_curve", params={"effect_size": effect_size, "alpha": alpha, "max_n": max_n, "ratio": ratio})
    result.add_table("Power Curve", table)
    result.add_plot("line", {"x": "N per Group", "y": "Power"}, title="Power Curve", data=table)
    result.summary = f"Power curve for effect size {effect_size:g}, alpha {alpha:g}, up to {max_n} per group."
    return result
