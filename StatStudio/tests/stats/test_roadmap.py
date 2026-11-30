import math

import numpy as np
import pytest

from statstudio.core import transform
from statstudio.core.project import Project, ReportRecord
from statstudio.core.table import DataTable
from statstudio.stats import (
    desirability,
    distributions,
    doe,
    hypothesis,
    multivariate,
    optimal_doe,
    power,
    predictive,
    quality,
    regression,
    simulator,
    survival,
    tolerance,
)


def test_spc_extended_rules_and_charts(sample_frame):
    frame = sample_frame.copy()
    for chart, kwargs in [
        ("cusum", {}),
        ("ewma", {}),
        ("laney_p", {"sample_size": 50}),
        ("laney_u", {"sample_size": 50}),
    ]:
        result = quality.spc_chart(frame.assign(defects=(frame["x"] > 10).astype(int)), "defects" if chart.startswith("laney") else "x", chart, **kwargs)
        assert result.tables
    result = quality.spc_chart(frame, "x", "imr", rules=8)
    status = result.tables[0].frame["Status"]
    assert set(status).issubset({"ok", "out", "rule2", "rule3", "rule4", "rule5", "rule6", "rule7", "rule8"})


def test_capability_methods_tolerance_and_screening(sample_frame):
    for method in ["moving_range", "overall", "rbar", "sbar", "pooled", "median_mr"]:
        result = quality.capability(sample_frame, "x", 0, 20, 10, method, "subgroup")
        assert "Cp" in result.tables[0].frame
    boxcox = quality.capability(sample_frame.assign(x=sample_frame["x"].abs() + 1), "x", 0, 30, 10, nonnormal="boxcox")
    assert boxcox.tables
    result = tolerance.tolerance_interval(sample_frame, "x")
    assert result.tables
    result = tolerance.tolerance_interval(sample_frame, "x", method="nonparametric")
    assert result.tables
    result = quality.process_screening(sample_frame, ["x", "y"])
    assert result.tables


def test_distribution_identification_and_gage_tolerance(sample_frame):
    positive = sample_frame.assign(x=sample_frame["x"].abs() + 1)
    result = distributions.fit_distribution(positive, "x", "weibull_min")
    assert "Anderson-Darling" in result.tables[1].frame["Metric"].tolist()
    result = distributions.distribution_id(positive, "x")
    assert "AICc" in result.tables[0].frame.columns
    balanced = sample_frame.groupby(["group", "flag"], group_keys=False).head(
        int(sample_frame.groupby(["group", "flag"]).size().min())
    )
    result = quality.gage_rr(balanced, "x", "group", "flag", tolerance=10)
    assert "%Tolerance" in result.tables[-1].frame.columns


def test_hypothesis_extensions(sample_frame):
    for method in ["games-howell", "tamhane", "fisher-lsd", "newman-keuls", "steel-dwass", "dunn"]:
        result = hypothesis.posthoc_test(sample_frame, "y", "group", method)
        assert result.tables
    with pytest.raises(ValueError, match="Hsu MCB"):
        hypothesis.posthoc_test(sample_frame, "y", "group", "hsu")
    assert hypothesis.sign_test(sample_frame, "x").tables
    assert hypothesis.one_sample_wilcoxon(sample_frame, "x").tables
    assert hypothesis.mood_median_test(sample_frame, "y", "group").tables
    assert hypothesis.friedman_test(sample_frame, ["x", "y", "z"]).tables
    assert hypothesis.runs_test(sample_frame, "x").tables
    assert hypothesis.equivalence_test(sample_frame, "y", "flag", 5).tables
    assert len(hypothesis.normality_test(sample_frame, "x").tables[0].frame) >= 2


def test_glm_exponentiation_matches_link_function(sample_frame):
    binary = sample_frame.assign(c=(sample_frame["x"] > sample_frame["x"].median()).astype(int))
    logit = regression.glm_regression(binary, "c", ["y"], "binomial", link="logit")
    assert "Odds Ratio" in logit.tables[0].frame.columns
    probit = regression.glm_regression(binary, "c", ["y"], "binomial", link="probit")
    assert "Odds Ratio" not in probit.tables[0].frame.columns
    assert "Risk Ratio" not in probit.tables[0].frame.columns
    counts = sample_frame.assign(c=np.arange(len(sample_frame)) % 5)
    poisson = regression.glm_regression(counts, "c", ["y"], "poisson", link="log")
    assert "Rate Ratio" in poisson.tables[0].frame.columns


def test_power_extensions():
    assert power.sample_size_paired_t().tables
    assert power.sample_size_equivalence().tables
    assert power.sample_size_variance().tables
    assert power.power_curve(max_n=20).tables


def test_multivariate_and_regression_extensions(sample_frame):
    result = multivariate.discriminant_analysis(sample_frame, "group", ["x", "y"], "lda", True)
    assert "Cross-Validated Accuracy" in result.tables[2].frame.columns
    assert multivariate.canonical_correlation(sample_frame, ["x"], ["y"]).tables
    binary = sample_frame.assign(c=(sample_frame["x"] > sample_frame["x"].median()).astype(int))
    result = regression.glm_regression(binary, "c", ["y"], "binomial", link="logit", test_size=0.2)
    assert any(table.title == "Holdout Validation" for table in result.tables)
    result = regression.gee_regression(sample_frame.assign(cluster=sample_frame["subgroup"]), "y", ["x"], "cluster")
    assert result.tables


def test_predictive_extensions(sample_frame):
    result = predictive.svm_model(sample_frame, "group", ["x", "y"], validation=20, seed=1)
    assert result.tables
    result = predictive.naive_bayes(sample_frame, "group", ["x", "y"], validation=20, seed=1)
    assert result.tables


def test_survival_extensions(sample_frame):
    frame = sample_frame.copy()
    frame["upper"] = frame["time"] + 1
    result = survival.interval_censored_weibull(frame, "time", "upper")
    assert result.tables
    assert survival.reliability_zero_failures(100, 5).tables


def test_zero_failure_reliability_uses_alpha_tail():
    confidence = 0.95
    units = 5
    test_time = 100.0
    shape = 1.0
    result = survival.reliability_zero_failures(test_time, units=units, confidence=confidence, shape=shape)
    row = result.tables[0].frame.iloc[0]
    expected_reliability = (1 - confidence) ** (1 / units)
    expected_failure_probability = 1 - expected_reliability
    expected_scale = test_time / ((-math.log(1 - confidence) / units) ** (1 / shape))
    expected_hazard = shape * (-math.log(1 - confidence) / units) / test_time
    expected_mtbf = expected_scale * math.gamma(1 + 1 / shape)
    assert row["Reliability at Test Time"] == pytest.approx(expected_reliability)
    assert row["Failure Probability Upper Bound"] == pytest.approx(expected_failure_probability)
    assert row["Weibull Scale Lower Bound"] == pytest.approx(expected_scale)
    assert row["MTBF Lower Bound"] == pytest.approx(expected_mtbf)
    assert row["Failure Rate Upper Bound"] == pytest.approx(expected_hazard)
    assert row["Mean Failure Rate Upper Bound"] == pytest.approx(1 / expected_mtbf)

    shape = 2.0
    result = survival.reliability_zero_failures(test_time, units=units, confidence=confidence, shape=shape)
    row = result.tables[0].frame.iloc[0]
    expected_scale = test_time / ((-math.log(1 - confidence) / units) ** (1 / shape))
    expected_mtbf = expected_scale * math.gamma(1 + 1 / shape)
    expected_hazard = shape * (-math.log(1 - confidence) / units) / test_time
    assert row["Failure Rate Upper Bound"] == pytest.approx(expected_hazard)
    assert row["Mean Failure Rate Upper Bound"] == pytest.approx(1 / expected_mtbf)
    assert row["Failure Rate Upper Bound"] != pytest.approx(1 / expected_mtbf)


def test_optimal_mixture_profiler_and_simulation(sample_frame):
    factors = [doe.Factor("A", 0, 1), doe.Factor("B", 0, 1)]
    design = optimal_doe.optimal_design(factors, 8, seed=1)
    assert len(design) >= 4
    mixture = optimal_doe.mixture_design(["A", "B", "C"], 3)
    assert len(mixture) == 6
    table = doe.full_factorial(factors, replicates=2, randomize=False)
    data = table.data.copy()
    data["response"] = 10 + 2 * data["A"] + 3 * data["B"] + 0.5 * data["A"] * data["B"]
    table = DataTable(data, name="DOE", metadata=table.metadata, specs=table.specs)
    result = doe.prediction_profiler(table, "response")
    assert result.tables
    result = simulator.simulate_response(table, "response", simulations=100, noise_sd=0.1)
    assert result.tables
    model, factors, _ = doe.fit_design_model(table, "response")
    goals = {f"{factor.name}": {"goal": "maximize", "low": 0, "high": 1} for factor in factors}
    models = {factor.name: model for factor in factors}
    result = desirability.multi_response_optimize(models, factors, goals)
    assert result.tables


def test_report_params_round_trip(tmp_path):
    record = ReportRecord(title="Test", html="<p>x</p>", kind="descriptive", params={"columns": ["x"], "group": None})
    assert ReportRecord.from_dict(record.to_dict()).params == record.params
    project = Project()
    project.add_report(record)
    loaded = Project.load(project.save(tmp_path / "params.sst"))
    assert loaded.reports[0].params == record.params


def test_doe_quadratic_effect_and_alias_detection():
    from types import SimpleNamespace

    assert doe._effect_value('Q("A")', 1.5) == pytest.approx(3.0)
    assert doe._effect_value('I(Q("A") ** 2)', 1.5) == pytest.approx(1.5)
    model = SimpleNamespace(
        model=SimpleNamespace(exog=np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]), exog_names=["Intercept", "A"])
    )
    aliases = doe._alias_table(model)
    assert "Exact dependency" in aliases["Term 2"].tolist()


def test_design_modifications(sample_frame):
    factors = [doe.Factor("A", 0, 1), doe.Factor("B", 0, 1)]
    table = doe.full_factorial(factors, randomize=False)
    assert len(doe.replicate_design(table, 2, randomize=False)) == 2 * len(table)
    assert len(doe.fold_factor(table, "A")) == 2 * len(table)
    assert len(doe.add_axial_points(table)) == len(table) + 4


def test_attribute_agreement(sample_frame):
    frame = sample_frame.head(12).copy()
    frame["appraiser"] = ["A", "B"] * 6
    frame["rating"] = ["pass", "pass", "fail", "fail", "pass", "pass"] * 2
    result = quality.attribute_agreement(frame, "subgroup", "appraiser", "rating")
    assert result.tables


def test_transform_preparation(sample_frame):
    table = DataTable(sample_frame, "Data")
    boxcox, _ = transform.boxcox_column(table, "x")
    assert "x_BoxCox" in boxcox.data.columns
    ranked = transform.rank_column(table, "x")
    assert "x_Rank" in ranked.data.columns
    binned = transform.bin_column(table, "x", 4)
    assert "x_Bin" in binned.data.columns
    split = transform.text_to_columns(DataTable(sample_frame.assign(code="a,b"), "Data"), "code")
    assert "code_1" in split.data.columns
