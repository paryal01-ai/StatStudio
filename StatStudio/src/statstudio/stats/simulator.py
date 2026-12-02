from __future__ import annotations

import math

import numpy as np
import polars as pl
import statsmodels.formula.api as smf

from statstudio.core.table import DataTable
from statstudio.stats.doe import _coded_frame, _model_terms, design_factors
from statstudio.stats.results import AnalysisResult


def simulate_response(
    table: DataTable,
    response: str,
    order: int = 2,
    simulations: int = 1000,
    noise_sd: float | None = None,
    distribution: str = "normal",
    lsl: float | None = None,
    usl: float | None = None,
    seed: int = 42,
) -> AnalysisResult:
    factors = design_factors(table)
    if not factors:
        raise ValueError("This table has no DOE design metadata.")
    if simulations < 10:
        raise ValueError("At least ten simulated runs are required.")
    frame = _coded_frame(table, factors, response)
    formula = f'Q("{response}") ~ ' + " + ".join(_model_terms(factors, order, frame=frame))
    model = smf.ols(formula, data=frame.to_dict(as_series=False)).fit()
    rng = np.random.default_rng(seed)
    actual_settings = pl.DataFrame({
        factor.name: rng.uniform(factor.low, factor.high, simulations) for factor in factors
    })
    coded = pl.DataFrame({
        factor.name: (actual_settings[factor.name] - factor.center) / factor.half_range if factor.half_range else pl.Series(factor.name, [0.0] * simulations)
        for factor in factors
    })
    systematic = np.asarray(model.predict(coded.to_dict(as_series=False)), dtype=float)
    sd = float(noise_sd if noise_sd is not None else np.sqrt(max(model.mse_resid, 0.0)))
    distribution = distribution.lower()
    if distribution in {"normal", "gaussian"}:
        noise = rng.normal(0.0, sd, simulations) if sd > 0 else np.zeros(simulations)
    elif distribution in {"lognormal", "lognormal_noise"}:
        if sd > 0:
            sigma_log = math.sqrt(math.log1p(sd ** 2))
            noise = rng.lognormal(mean=-0.5 * sigma_log ** 2, sigma=sigma_log, size=simulations) - 1.0
        else:
            noise = np.zeros(simulations)
    elif distribution in {"uniform", "uniform_noise"}:
        half = sd * np.sqrt(3)
        noise = rng.uniform(-half, half, simulations)
    else:
        noise = rng.normal(0.0, sd, simulations) if sd > 0 else np.zeros(simulations)
    simulated = systematic + noise
    data = actual_settings.with_columns([
        pl.Series("Systematic", systematic),
        pl.Series("Noise", noise),
        pl.Series("Simulated", simulated),
    ])
    if lsl is not None and usl is not None:
        data = data.with_columns(
            ((pl.col("Simulated") >= lsl) & (pl.col("Simulated") <= usl)).alias("Within Spec")
        )
        yield_rate = float(data["Within Spec"].mean())
    else:
        yield_rate = np.nan
    table_result = AnalysisResult(
        title=f"Response Simulation: {response}",
        analysis_type="response_simulation",
        params={"response": response, "order": order, "simulations": simulations, "noise_sd": noise_sd, "distribution": distribution, "lsl": lsl, "usl": usl, "seed": seed},
        source_table=table.name,
    )
    table_result.add_table("Simulation Summary", pl.DataFrame([{
        "Simulations": simulations,
        "Noise Std Dev": sd,
        "Noise Distribution": distribution,
        "Mean": float(np.mean(simulated)),
        "Std Dev": float(np.std(simulated, ddof=1)),
        "P05": float(np.quantile(simulated, 0.05)),
        "P50": float(np.quantile(simulated, 0.50)),
        "P95": float(np.quantile(simulated, 0.95)),
        "Within Spec": yield_rate,
        "Expected PPM": (1 - yield_rate) * 1e6 if np.isfinite(yield_rate) else np.nan,
    }]))
    table_result.add_table("Simulated Runs (first 200)", data.head(200), include_in_report=False)
    table_result.add_plot("histogram", {"column": "Simulated", "lsl": lsl, "usl": usl}, title=f"Simulated {response}", data=data)
    if lsl is not None or usl is not None:
        table_result.add_plot("capability", {"column": "Simulated", "lsl": lsl, "usl": usl}, title=f"Simulated Capability: {response}", data=data)
    table_result.add_model("doe_model", model)
    table_result.summary = (
        f"{simulations} simulations from the fitted model; mean {np.mean(simulated):.6g}, "
        f"std dev {np.std(simulated, ddof=1):.6g}"
        + (f", within-spec {yield_rate:.2%}." if np.isfinite(yield_rate) else ".")
    )
    return table_result
