from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from statstudio.stats import correlation, distributions, doe, hypothesis, multivariate, predictive, quality, regression, survival, timeseries

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "master.csv"
OUT = ROOT / "results" / "python.json"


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
    found = optional_table(result, title)
    if found is None:
        raise KeyError(f"{result.title}: {title}")
    return found


def optional_table(result, title: str) -> pd.DataFrame | None:
    for item in result.tables:
        if item.title == title:
            return item.frame
    return None


def metric(frame: pd.DataFrame, label: str, value_column: str = "Value") -> Any:
    match = frame.loc[frame["Metric"].astype(str) == label, value_column]
    return match.iloc[0] if len(match) else None


def row_by(frame: pd.DataFrame, column: str, value: Any) -> pd.Series:
    match = frame.loc[frame[column].astype(str) == str(value)]
    return match.iloc[0]


def step_value(frame: pd.DataFrame, time_column: str, value_column: str, time: float) -> float:
    subset = frame.loc[pd.to_numeric(frame[time_column], errors="coerce") <= time]
    if subset.empty:
        return 1.0
    return float(pd.to_numeric(subset[value_column], errors="coerce").iloc[-1])


def main() -> None:
    frame = pd.read_csv(DATA)
    out: dict[str, Any] = {}

    summary = distributions.distribution_summary(frame, ["y"], group="group")
    summary_table = table(summary, "Summary Statistics")
    normal_table = table(summary, "Normality (Shapiro-Wilk)")
    for group in ["A", "B", "C"]:
        row = row_by(summary_table, "Group", group)
        normal = row_by(normal_table, "Group", group)
        for key in ["N", "Missing", "Mean", "Std Dev", "Std Error", "CI Low", "CI High", "Min", "Q1", "Median", "Q3", "Max", "Skewness", "Kurtosis"]:
            out[f"distribution.{group}.{key}"] = number(row[key])
        out[f"distribution.{group}.shapiro_W"] = number(normal["W"])
        out[f"distribution.{group}.shapiro_p"] = number(normal["p-value"])

    fit_cont = hypothesis.fit_y_by_x(frame, "y", "x1")
    coefficients = table(fit_cont, "Coefficients").set_index("Term")
    metrics = table(fit_cont, "Model Metrics")
    out["fit_yx_cont.intercept"] = number(coefficients.loc['Intercept', "Estimate"])
    out["fit_yx_cont.slope"] = number(coefficients.loc['Q("x1")', "Estimate"])
    out["fit_yx_cont.slope_se"] = number(coefficients.loc['Q("x1")', "Std Error"])
    out["fit_yx_cont.slope_ci_low"] = number(coefficients.loc['Q("x1")', "CI Low"])
    out["fit_yx_cont.slope_ci_high"] = number(coefficients.loc['Q("x1")', "CI High"])
    for key in ["N", "R-squared", "Adjusted R-squared", "F statistic", "Model p-value", "AIC", "BIC"]:
        out[f"fit_yx_cont.{key}"] = number(metric(metrics, key))
    out["fit_yx_cont.rmse"] = number(metric(metrics, "Residual std error"))

    fit_anova = hypothesis.fit_y_by_x(frame, "y", "machine")
    anova = table(fit_anova, "ANOVA").iloc[0]
    out["fit_yx_anova.F"] = number(anova["F"])
    out["fit_yx_anova.p"] = number(anova["p-value"])
    out["fit_yx_anova.df_between"] = number(anova["df Between"])
    out["fit_yx_anova.df_within"] = number(anova["df Within"])
    means = table(fit_anova, "Group Means")
    for group in ["M1", "M2", "M3"]:
        row = row_by(means, "machine", group)
        out[f"fit_yx_anova.mean_{group}"] = number(row["Mean"])
        out[f"fit_yx_anova.sd_{group}"] = number(row["Std Dev"])
        out[f"fit_yx_anova.n_{group}"] = number(row["N"])
    levene = table(fit_anova, "Homogeneity of Variance").iloc[0]
    out["fit_yx_anova.levene_F"] = number(levene["Statistic"])
    out["fit_yx_anova.levene_p"] = number(levene["p-value"])

    fit_model = regression.linear_regression(frame, "y", ["x1", "x2", "machine", "group"], interactions=False)
    coef = table(fit_model, "Coefficients").set_index("Term")
    terms = {
        "intercept": "Intercept",
        "x1": 'Q("x1")',
        "x2": 'Q("x2")',
        "machine_M2": 'C(Q("machine"))[T.M2]',
        "machine_M3": 'C(Q("machine"))[T.M3]',
        "group_B": 'C(Q("group"))[T.B]',
        "group_C": 'C(Q("group"))[T.C]',
    }
    for key, term in terms.items():
        out[f"fit_model.{key}"] = number(coef.loc[term, "Estimate"])
        out[f"fit_model.{key}_se"] = number(coef.loc[term, "Std Error"])
    metrics = table(fit_model, "Model Metrics")
    for key in ["N", "R-squared", "Adjusted R-squared", "F statistic", "Model p-value", "AIC", "BIC"]:
        out[f"fit_model.{key}"] = number(metric(metrics, key))
    out["fit_model.rmse"] = number(metric(metrics, "Residual std error"))

    cont = hypothesis.contingency_table(frame, "category", "machine")
    tests = table(cont, "Tests").set_index("Test")
    out["contingency.pearson"] = number(tests.loc["Pearson Chi-Square", "Statistic"])
    out["contingency.pearson_df"] = number(tests.loc["Pearson Chi-Square", "df"])
    out["contingency.pearson_p"] = number(tests.loc["Pearson Chi-Square", "p-value"])
    out["contingency.G"] = number(tests.loc["Likelihood-Ratio G", "Statistic"])
    out["contingency.G_p"] = number(tests.loc["Likelihood-Ratio G", "p-value"])
    association = table(cont, "Association").iloc[0]
    out["contingency.cramers_v"] = number(association["Cramer's V"])
    out["contingency.min_expected"] = number(association["Min Expected"])
    fisher = hypothesis.contingency_table(frame, "shift", "defect")
    out["fisher.p"] = number(table(fisher, "Fisher Exact").iloc[0]["p-value"])

    corr = correlation.correlation_matrix(frame, ["x1", "x2", "x3", "y"])
    corr_matrix = table(corr, "Correlation Matrix").set_index("Variable")
    out["correlation.x1_y"] = number(corr_matrix.loc["x1", "y"])
    out["correlation.x2_y"] = number(corr_matrix.loc["x2", "y"])
    out["correlation.x3_y"] = number(corr_matrix.loc["x3", "y"])

    pca_result = multivariate.pca(frame, ["x1", "x2", "x3", "y"], n_components=4, standardize=True)
    explained = table(pca_result, "Explained Variance")
    loadings = table(pca_result, "Loadings")
    out["pca.eigenvalues"] = [number(value) for value in explained["Eigenvalue"]]
    out["pca.varprop"] = [number(value) for value in explained["Variance Explained"]]
    out["pca.loadings"] = {
        str(row["Variable"]): [number(row["PC1"]), number(row["PC2"]), number(row["PC3"]), number(row["PC4"])]
        for _, row in loadings.iterrows()
    }

    mixed = regression.mixed_model(frame, "y", ["x1", "group"], "part")
    fixed = table(mixed, "Fixed Effects").set_index("Term")
    out["mixed.x1"] = number(fixed.loc['Q("x1")', "Estimate"])
    out["mixed.intercept"] = number(fixed.loc["Intercept", "Estimate"])
    random = table(mixed, "Random Effects").set_index("Effect")
    out["mixed.random_variance"] = number(random.loc["Group", "Variance"])
    out["mixed.residual_variance"] = number(random.loc["Residual", "Variance"])
    components = table(mixed, "Variance Components").iloc[0]
    out["mixed.icc"] = number(components["ICC"])
    emm = optional_table(mixed, "Estimated Marginal Means")
    if emm is not None:
        emm_group = emm.loc[emm["Factor"].astype(str) == "group"]
        for _, row in emm_group.iterrows():
            out[f"mixed.emm_{row['Level']}"] = number(row["EMM"])
    metrics = table(mixed, "Model Metrics")
    out["mixed.log_likelihood"] = number(metric(metrics, "Log likelihood"))
    out["mixed.converged"] = int(bool(metric(metrics, "Converged")))

    spc_specs = {
        "imr": dict(column="spc_measure", chart="imr"),
        "xbar_r": dict(column="spc_measure", chart="xbar_r", subgroup="subgroup"),
        "xbar_s": dict(column="spc_measure", chart="xbar_s", subgroup="subgroup"),
        "p": dict(column="defectives", chart="p", sample_size_column="sample_size"),
        "np": dict(column="defectives", chart="np", sample_size=50),
        "c": dict(column="defects", chart="c", sample_size=50),
        "u": dict(column="defects", chart="u", sample_size_column="sample_size"),
    }
    for name, kwargs in spc_specs.items():
        chart = quality.spc_chart(frame, **kwargs)
        data = table(chart, "Control Chart Data")
        out[f"spc.{name}.center"] = number(data["Center"].iloc[0])
        out[f"spc.{name}.ucl"] = number(data["UCL"].iloc[0])
        out[f"spc.{name}.lcl"] = number(data["LCL"].iloc[0])
        out[f"spc.{name}.points"] = int(len(data))
        if "MR Center" in data:
            out[f"spc.{name}.spread_center"] = number(data["MR Center"].iloc[0])
            out[f"spc.{name}.spread_ucl"] = number(data["MR UCL"].iloc[0])
            out[f"spc.{name}.spread_lcl"] = number(data["MR LCL"].iloc[0])
        if "R Center" in data:
            out[f"spc.{name}.spread_center"] = number(data["R Center"].iloc[0])
            out[f"spc.{name}.spread_ucl"] = number(data["R UCL"].iloc[0])
            out[f"spc.{name}.spread_lcl"] = number(data["R LCL"].iloc[0])
        if "S Center" in data:
            out[f"spc.{name}.spread_center"] = number(data["S Center"].iloc[0])
            out[f"spc.{name}.spread_ucl"] = number(data["S UCL"].iloc[0])
            out[f"spc.{name}.spread_lcl"] = number(data["S LCL"].iloc[0])

    capability = quality.capability(frame, "spc_measure", lsl=10, usl=40, target=25, sigma_method="sbar", subgroup="subgroup")
    cap = table(capability, "Capability Indices").iloc[0]
    for key in ["N", "Mean", "Std Dev (Within)", "Std Dev (Overall)", "Cp", "Cpl", "Cpu", "Cpk", "Pp", "Ppl", "Ppu", "Ppk", "Cpm", "PPM Below", "PPM Above", "PPM Total", "Sigma Level"]:
        out[f"capability.{key}"] = number(cap[key])

    pareto = quality.pareto_chart(frame, "category")
    pareto_data = table(pareto, "Pareto Data")
    out["pareto.categories"] = [str(value) for value in pareto_data["Category"]]
    out["pareto.counts"] = [number(value) for value in pareto_data["Count"]]
    out["pareto.percent"] = [number(value) for value in pareto_data["Percent"]]

    for design, kwargs in [
        ("crossed", dict(design="crossed", interaction=True)),
        ("nested", dict(design="nested", interaction=True)),
        ("expanded", dict(design="expanded", interaction=True, batch="batch")),
    ]:
        part_column = "nesting" if design == "nested" else "part"
        gage = quality.gage_rr(frame, "measure", part_column, "operator", **kwargs)
        summary_row = table(gage, "Gage R&R Summary").iloc[0]
        comp = table(gage, "Variance Components").set_index("Component")
        out[f"gage.{design}.grr_contribution"] = number(summary_row["Gage R&R %Contribution"])
        out[f"gage.{design}.grr_study"] = number(summary_row["Gage R&R %Study Var"])
        out[f"gage.{design}.ndc"] = number(summary_row["ndc"])
        repeatability = float(comp.loc["Repeatability", "Variance"])
        if design == "expanded":
            reproducibility = sum(float(comp.loc[name, "Variance"]) for name in ["Operator", "Operator x Batch", "Interaction (3-way)"])
            part_variance = float(comp.loc["Part (Batch)", "Variance"])
        elif design == "nested":
            reproducibility = float(comp.loc["Operator", "Variance"])
            part_variance = float(comp.loc["Part (Operator)", "Variance"])
        else:
            reproducibility = float(comp.loc["Operator", "Variance"]) + float(comp.loc["Interaction", "Variance"])
            part_variance = float(comp.loc["Part", "Variance"])
        total_variance = float(comp.loc["Total", "Variance"])
        for component, variance in [
            ("Repeatability", repeatability),
            ("Reproducibility", reproducibility),
            ("Part", part_variance),
            ("Total", total_variance),
        ]:
            out[f"gage.{design}.{component}.variance"] = number(variance)
            out[f"gage.{design}.{component}.study"] = number(math.sqrt(variance / total_variance) * 100) if total_variance else None

    km = survival.kaplan_meier(frame, "surv_time", "event", group="group")
    km_data = table(km, "Survival Estimates")
    for group in ["A", "B", "C"]:
        subset = km_data.loc[km_data["Group"].astype(str) == group]
        median_rows = subset.loc[pd.to_numeric(subset["Survival"], errors="coerce") <= 0.5]
        out[f"survival.{group}.median"] = number(median_rows["Time"].iloc[0]) if len(median_rows) else None
        for time in [10, 25, 50]:
            out[f"survival.{group}.s{time}"] = number(step_value(subset, "Time", "Survival", time))
    logrank = survival.logrank_test(frame, "surv_time", "event", "shift")
    lr = table(logrank, "Log-Rank Test").iloc[0]
    out["survival.logrank_stat"] = number(lr["Chi-Square"])
    out["survival.logrank_p"] = number(lr["p-value"])

    cox = survival.cox_regression(frame, "surv_time", "event", ["x1", "group"])
    cox_coef = table(cox, "Coefficients").set_index("Term")
    for key, term in {"x1": "x1", "group_B": "group_B", "group_C": "group_C"}.items():
        out[f"survival.cox.{key}"] = number(cox_coef.loc[term, "Coefficient"])
        out[f"survival.cox.{key}_hr"] = number(cox_coef.loc[term, "Hazard Ratio"])
        out[f"survival.cox.{key}_p"] = number(cox_coef.loc[term, "p-value"])
    out["survival.cox.log_likelihood"] = number(metric(table(cox, "Model Metrics"), "Log likelihood"))

    cif = survival.cumulative_incidence(frame, "surv_time", "cause", event_value=1, competing_value=2, group="group")
    cif_data = table(cif, "Cumulative Incidence")
    for group in ["A", "B", "C"]:
        subset = cif_data.loc[cif_data["Group"].astype(str) == group]
        for time in [20, 40, 60]:
            out[f"survival.cif_{group}_{time}"] = number(step_value(subset, "Time", "CIF Event", time))

    weibull = survival.weibull_aft(frame, "life_time", "failure")
    weibull_metrics = table(weibull, "Model Metrics")
    out["weibull.shape"] = number(metric(weibull_metrics, "Shape"))
    out["weibull.scale"] = number(metric(weibull_metrics, "Scale (reference)"))
    out["weibull.log_likelihood"] = number(metric(weibull_metrics, "Log likelihood"))
    out["weibull.aic"] = number(metric(weibull_metrics, "AIC"))
    weibull_aft = survival.weibull_aft(frame, "life_time", "failure", predictors=["x1"])
    weibull_aft_parameters = table(weibull_aft, "Parameters").set_index("Parameter")
    out["weibull_aft.shape"] = number(weibull_aft_parameters.loc["Shape (Weibull)", "Estimate"])
    out["weibull_aft.x1"] = number(weibull_aft_parameters.loc["x1", "Estimate"])
    out["weibull_aft.x1_time_ratio"] = number(weibull_aft_parameters.loc["x1", "Time Ratio"])
    out["weibull_aft.log_likelihood"] = number(metric(table(weibull_aft, "Model Metrics"), "Log likelihood"))

    ts_summary = timeseries.time_series_summary(frame, "ts_value")
    summary_row = table(ts_summary, "Summary").iloc[0]
    for key in ["N", "Mean", "Std Dev", "Min", "Max", "First Difference Std Dev"]:
        out[f"ts.summary.{key}"] = number(summary_row[key])
    acf_values = timeseries.acf_pacf(frame, "ts_value", lags=12)
    acf_table = table(acf_values, "Autocorrelations")
    out["ts.acf"] = [number(value) for value in acf_table["ACF"]]
    out["ts.pacf"] = [number(value) for value in acf_table["PACF"]]
    decomp = timeseries.decomposition(frame, "ts_value", period=12)
    decomp_table = table(decomp, "Components")
    out["ts.decomp.trend"] = [number(value) for value in decomp_table["Trend"]]
    out["ts.decomp.seasonal"] = [number(value) for value in decomp_table["Seasonal"]]
    out["ts.decomp.residual"] = [number(value) for value in decomp_table["Residual"]]
    stl = timeseries.stl_decomposition(frame, "ts_value", period=12, seasonal=13)
    strengths = table(stl, "Strengths").iloc[0]
    out["ts.stl.trend_strength"] = number(strengths["Trend Strength"])
    out["ts.stl.seasonal_strength"] = number(strengths["Seasonal Strength"])
    out["ts.stl.remainder_sd"] = number(strengths["Remainder SD"])
    forecast = timeseries.forecast(frame, "ts_value", method="auto", period=12, horizon=6)
    forecast_table = table(forecast, "Forecast")
    out["forecast.auto.method"] = str(metric(table(forecast, "Model"), "Model"))
    out["forecast.auto.aic"] = number(metric(table(forecast, "Model"), "AIC"))
    out["forecast.auto.mean"] = [number(value) for value in forecast_table["Forecast"]]
    manual = timeseries.forecast(frame, "ts_value", method="manual", period=1, horizon=6, order=(1, 1, 0), seasonal_order=(0, 0, 0, 0))
    manual_table = table(manual, "Forecast")
    out["forecast.manual.aic"] = number(metric(table(manual, "Model"), "AIC"))
    out["forecast.manual.mean"] = [number(value) for value in manual_table["Forecast"]]

    design_specs = {
        "full": (doe.full_factorial, dict(replicates=2, center_points=2, randomize=False)),
        "ccd": (doe.central_composite, dict(center_points=3, replicates=1, randomize=False)),
        "box_behnken": (doe.box_behnken, dict(center_points=3, replicates=1, randomize=False)),
    }
    factors = [doe.Factor(name) for name in ["A", "B", "C"]]
    for name, (builder, kwargs) in design_specs.items():
        design = builder(factors, **kwargs)
        design_frame = design.display_df()
        diagnostics = doe.design_diagnostics(design)
        dvalues = diagnostics.tables[0].frame
        out[f"doe.{name}.runs"] = int(len(design_frame))
        out[f"doe.{name}.coded"] = [
            [number(row["A"]), number(row["B"]), number(row["C"])]
            for _, row in design_frame.iterrows()
        ]
        out[f"doe.{name}.d_efficiency"] = number(metric(dvalues, "D-efficiency"))
        out[f"doe.{name}.max_correlation"] = number(metric(dvalues, "Max |correlation|"))

    ml_specs = {
        "cart": (predictive.cart, dict(max_depth=4, cp=0.01, validation=0, seed=12345)),
        "neural": (predictive.neural_network, dict(hidden=5, decay=0.01, max_iter=200, validation=0, seed=12345)),
        "random_forest": (predictive.random_forest, dict(trees=300, mtry=None, min_leaf=5, validation=0, seed=12345)),
        "xgboost": (predictive.xgboost_model, dict(rounds=40, max_depth=2, learning_rate=0.1, validation=0, seed=12345)),
        "automl": (predictive.automl, dict(validation=0, folds=5, seed=12345, max_depth=4, cp=0.01, rf_trees=300, rf_mtry=None, rf_min_leaf=5, rounds=40, boost_depth=2, learning_rate=0.1, hidden=5, decay=0.01, max_iter=200)),
    }
    predictor_names = ["x1", "x2", "x3", "machine", "group", "shift"]
    for name, (builder, kwargs) in ml_specs.items():
        try:
            result = builder(frame, "ml_y", predictor_names, criterion="regression", **kwargs)
            if name == "automl":
                best = table(result, "Best Model")
                out["ml.automl.selected"] = str(metric(best, "Selected model"))
                out["ml.automl.cv_score"] = number(metric(best, "CV score"))
                out["ml.automl.train_rmse"] = number(metric(best, "RMSE"))
                out["ml.automl.test_rmse"] = number(metric(best, "Test RMSE"))
                out["ml.automl.train_r2"] = number(metric(best, "R-squared"))
            else:
                model_table = table(result, "Model Summary")
                out[f"ml.{name}.test_rmse"] = number(metric(model_table, "Test RMSE"))
                out[f"ml.{name}.train_rmse"] = number(metric(model_table, "Train RMSE"))
                out[f"ml.{name}.test_r2"] = number(metric(model_table, "Test R-squared"))
                out[f"ml.{name}.train_r2"] = number(metric(model_table, "Train R-squared"))
        except Exception as exc:
            out[f"ml.{name}.error"] = f"{type(exc).__name__}: {exc}"

    out["environment"] = {
        "python": ".".join(str(part) for part in __import__("sys").version_info[:3]),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "seed": 20261123,
    }
    OUT.write_text(json.dumps(out, indent=2, allow_nan=True), encoding="utf-8")
    print(f"Wrote {len(out)} Python metrics to {OUT}")


if __name__ == "__main__":
    main()
