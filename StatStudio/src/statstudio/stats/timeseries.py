from __future__ import annotations


from typing import Any

import numpy as np
import polars as pl
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from statstudio.core import dtypes
from statstudio.stats.results import AnalysisResult


def _metric_frame(rows: list[tuple[Any, Any]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "Metric": [str(metric) for metric, _ in rows],
            "Value": pl.Series([value for _, value in rows], dtype=pl.Object),
        }
    )


def _values_array(series: pl.Series | np.ndarray | list[Any]) -> np.ndarray:
    if isinstance(series, pl.Series):
        return series.to_numpy()
    return np.asarray(series, dtype=float)


def _series(df: pl.DataFrame, column: str) -> pl.Series:
    if column not in df.columns:
        raise KeyError(column)
    series = df[column].cast(pl.Float64, strict=False)
    if dtypes.is_float(series.dtype):
        series = series.fill_nan(None)
    if series.null_count():
        raise ValueError(
            "The time series contains missing values; impute or remove them before analysis."
        )
    return series


def _x_values(series: pl.Series) -> list[int]:
    return list(range(len(series)))


def time_series_summary(df: pl.DataFrame, column: str, period: int | None = None) -> AnalysisResult:
    series = _series(df, column)
    if len(series) < 2:
        raise ValueError("At least two observations are required.")
    values = series.to_numpy()
    differences = np.diff(values)
    table = pl.DataFrame(
        [
            {
                "Column": column,
                "N": len(series),
                "Start": str(0),
                "End": str(len(series) - 1),
                "Mean": float(np.mean(values)),
                "Std Dev": float(np.std(values, ddof=1)),
                "Min": float(np.min(values)),
                "Max": float(np.max(values)),
                "First Difference Std Dev": float(np.std(differences, ddof=1)) if len(differences) else np.nan,
                "Period": period,
            }
        ]
    )
    result = AnalysisResult(title=f"Time Series Summary: {column}", analysis_type="ts_summary", params={"column": column, "period": period})
    result.add_table("Summary", table)
    line_frame = pl.DataFrame({"Index": _x_values(series), "Value": values})
    result.add_plot("line", {"x": "Index", "y": "Value"}, title=f"Time Series: {column}", data=line_frame)
    result.summary = f"{len(series)} observations from {0} to {len(series) - 1}."
    return result


def acf_pacf(df: pl.DataFrame, column: str, lags: int = 20) -> AnalysisResult:
    series = _series(df, column)
    if len(series) < 3:
        raise ValueError("At least three observations are required for ACF and PACF.")
    lags = max(1, min(lags, len(series) - 1))
    values = series.to_numpy()
    acf_values = acf(values, nlags=lags, fft=False)
    pacf_values = pacf(values, nlags=lags, method="ywm")
    acf_frame = pl.DataFrame(
        {
            "Lag": np.arange(len(acf_values)),
            "ACF": acf_values,
            "PACF": pacf_values[: len(acf_values)],
        }
    )
    result = AnalysisResult(title=f"ACF and PACF: {column}", analysis_type="acf_pacf", params={"column": column, "lags": lags})
    result.add_table("Autocorrelations", acf_frame)
    result.add_plot("acf_pacf", {"lags": list(range(len(acf_values))), "acf": acf_values.tolist(), "pacf": pacf_values[: len(acf_values)].tolist()}, title=f"ACF and PACF: {column}")
    result.summary = f"Computed {lags} lags for {len(series)} observations."
    return result


def stationarity_tests(df: pl.DataFrame, column: str) -> AnalysisResult:
    series = _series(df, column)
    values = series.to_numpy()
    rows = []
    try:
        adf_result = adfuller(values, autolag="AIC")
        rows.append(
            {
                "Test": "Augmented Dickey-Fuller",
                "Statistic": adf_result[0],
                "p-value": adf_result[1],
                "Lags": adf_result[2],
                "N": adf_result[3],
                "Conclusion": "Stationary" if adf_result[1] < 0.05 else "Non-stationary",
            }
        )
    except Exception as exc:
        rows.append({"Test": "Augmented Dickey-Fuller", "Statistic": np.nan, "p-value": np.nan, "Conclusion": str(exc)})
    try:
        kpss_result = kpss(values, regression="c", nlags="auto")
        rows.append(
            {
                "Test": "KPSS",
                "Statistic": kpss_result[0],
                "p-value": kpss_result[1],
                "Lags": kpss_result[2],
                "N": len(series),
                "Conclusion": "Non-stationary" if kpss_result[1] < 0.05 else "Stationary",
            }
        )
    except Exception as exc:
        rows.append({"Test": "KPSS", "Statistic": np.nan, "p-value": np.nan, "Conclusion": str(exc)})
    result = AnalysisResult(title=f"Stationarity Tests: {column}", analysis_type="stationarity", params={"column": column})
    result.add_table("Tests", pl.DataFrame(rows))
    result.summary = "ADF tests the null of a unit root; KPSS tests the null of stationarity."
    return result


def decomposition(df: pl.DataFrame, column: str, period: int, model: str = "additive") -> AnalysisResult:
    series = _series(df, column)
    if period < 2:
        raise ValueError("Period must be at least 2.")
    if len(series) < 2 * period:
        raise ValueError("At least two full periods are required.")
    values = series.to_numpy()
    count = len(values)
    if period % 2 == 0:
        weights = np.r_[0.5, np.ones(period - 1), 0.5] / period
    else:
        weights = np.ones(period) / period
    trend_values = np.convolve(values, weights, mode="valid")
    pad = (len(weights) - 1) // 2
    trend = np.full(count, np.nan)
    trend[pad:pad + len(trend_values)] = trend_values

    if model not in {"additive", "multiplicative"}:
        raise ValueError("Decomposition model must be additive or multiplicative.")
    if model == "multiplicative":
        if np.any(values <= 0) or np.nanmin(trend) <= 0:
            raise ValueError("Multiplicative decomposition requires positive observations and trend.")
        detrended = values / trend
    else:
        detrended = values - trend

    seasonal_values = np.full(period, np.nan)
    for phase in range(period):
        phase_values = detrended[phase::period]
        finite = phase_values[np.isfinite(phase_values)]
        if len(finite):
            seasonal_values[phase] = float(np.mean(finite))
    if model == "multiplicative":
        finite_seasonal = seasonal_values[np.isfinite(seasonal_values)]
        if len(finite_seasonal) and float(np.mean(finite_seasonal)) != 0:
            seasonal_values = seasonal_values / float(np.mean(finite_seasonal))
    else:
        finite_seasonal = seasonal_values[np.isfinite(seasonal_values)]
        if len(finite_seasonal):
            seasonal_values = seasonal_values - float(np.mean(finite_seasonal))
    seasonal = seasonal_values[np.arange(count) % period]

    if model == "multiplicative":
        with np.errstate(divide="ignore", invalid="ignore"):
            residual = values / (trend * seasonal)
    else:
        residual = values - trend - seasonal

    table = pl.DataFrame(
        {
            "Index": _x_values(series),
            "Observed": values,
            "Trend": trend,
            "Seasonal": seasonal,
            "Residual": residual,
        }
    )
    result = AnalysisResult(title=f"Seasonal Decomposition: {column}", analysis_type="decomposition", params={"column": column, "period": period, "model": model})
    result.add_table("Components", table.head(200), include_in_report=False)
    result.add_plot("decomposition", {}, title=f"Seasonal Decomposition: {column}", data=table)
    result.summary = f"{model.title()} decomposition with period {period}."
    return result


def arima_forecast(
    df: pl.DataFrame,
    column: str,
    order: tuple[int, int, int] = (1, 1, 0),
    seasonal_order: tuple[int, int, int, int] | None = None,
    steps: int = 12,
) -> AnalysisResult:
    series = _series(df, column)
    if len(series) < 10:
        raise ValueError("At least ten observations are recommended for ARIMA.")
    values = series.to_numpy()
    try:
        model = ARIMA(values, order=order, seasonal_order=seasonal_order or (0, 0, 0, 0))
        fit = model.fit()
    except Exception as exc:
        raise ValueError(f"ARIMA fit failed: {exc}") from exc
    forecast = fit.get_forecast(steps=steps)
    mean = np.asarray(forecast.predicted_mean, dtype=float)
    conf = np.asarray(forecast.conf_int(), dtype=float)
    future_index = list(range(len(series), len(series) + steps))
    forecast_table = pl.DataFrame(
        {
            "Observation": future_index,
            "Forecast": mean,
            "CI Low": conf[:, 0],
            "CI High": conf[:, 1],
        }
    )
    actual_frame = pl.DataFrame({"Index": _x_values(series), "Actual": values})
    plot_frame = pl.concat(
        [
            actual_frame,
            pl.DataFrame(
                {
                    "Index": future_index,
                    "Forecast": mean,
                    "CI Low": conf[:, 0],
                    "CI High": conf[:, 1],
                }
            ),
        ],
        how="diagonal_relaxed",
    )
    result = AnalysisResult(
        title=f"ARIMA Forecast: {column}",
        analysis_type="arima",
        params={"column": column, "order": list(order), "seasonal_order": list(seasonal_order or (0, 0, 0, 0)), "steps": steps},
    )
    result.add_table("Forecast", forecast_table)
    result.add_table(
        "Model Metrics",
        _metric_frame(
            [
                ("Order", str(order)),
                ("Seasonal order", str(seasonal_order or (0, 0, 0, 0))),
                ("AIC", fit.aic),
                ("BIC", fit.bic),
                ("N", len(series)),
            ]
        ),
    )
    result.add_plot("forecast", {"x": "Index", "actual": "Actual", "forecast": "Forecast", "lower": "CI Low", "upper": "CI High"}, title=f"ARIMA Forecast: {column}", data=plot_frame)
    result.summary = f"ARIMA{order} forecast for {steps} periods. AIC = {fit.aic:.4g}."
    return result


def exponential_smoothing(
    df: pl.DataFrame,
    column: str,
    trend: str | None = "add",
    seasonal: str | None = None,
    period: int | None = None,
    steps: int = 12,
) -> AnalysisResult:
    series = _series(df, column)
    values = series.to_numpy()
    try:
        model = ExponentialSmoothing(
            values,
            trend=trend,
            seasonal=seasonal,
            seasonal_periods=period if seasonal else None,
            initialization_method="estimated",
        )
        fit = model.fit()
        forecast = fit.forecast(steps)
    except Exception as exc:
        raise ValueError(f"Exponential smoothing failed: {exc}") from exc
    forecast_values = np.asarray(forecast, dtype=float)
    future_index = [str(value) for value in range(len(series), len(series) + len(forecast_values))]
    frame = pl.DataFrame({"Index": future_index, "Forecast": forecast_values})
    result = AnalysisResult(
        title=f"Exponential Smoothing: {column}",
        analysis_type="exponential_smoothing",
        params={"column": column, "trend": trend, "seasonal": seasonal, "period": period, "steps": steps},
    )
    result.add_table("Forecast", frame)
    result.add_table("Model Metrics", _metric_frame([("AIC", fit.aic), ("BIC", fit.bic), ("N", len(series))]))
    result.summary = f"Forecast for {steps} periods; AIC = {fit.aic:.4g}."
    return result


def stl_decomposition(
    df: pl.DataFrame,
    column: str,
    period: int,
    seasonal: int = 7,
    robust: bool = False,
) -> AnalysisResult:
    from statsmodels.tsa.seasonal import STL

    series = _series(df, column)
    if period < 2:
        raise ValueError("Period must be at least 2.")
    if len(series) < 2 * period:
        raise ValueError("At least two full periods are required.")
    seasonal = max(3, int(seasonal))
    if seasonal % 2 == 0:
        seasonal += 1
    values = series.to_numpy()
    try:
        outcome = STL(values, period=period, seasonal=seasonal, robust=robust).fit()
    except Exception as exc:
        raise ValueError(f"STL decomposition failed: {exc}") from exc
    trend = np.asarray(outcome.trend, dtype=float)
    seasonal_values = np.asarray(outcome.seasonal, dtype=float)
    residual = np.asarray(outcome.resid, dtype=float)
    table = pl.DataFrame(
        {
            "Index": _x_values(series),
            "Observed": values,
            "Trend": trend,
            "Seasonal": seasonal_values,
            "Residual": residual,
        }
    )
    trend_strength = max(0.0, 1 - float(np.var(residual)) / float(np.var(trend + residual))) if np.var(trend + residual) else np.nan
    seasonal_strength = max(0.0, 1 - float(np.var(residual)) / float(np.var(seasonal_values + residual))) if np.var(seasonal_values + residual) else np.nan
    result = AnalysisResult(title=f"STL Decomposition: {column}", analysis_type="stl", params={"column": column, "period": period, "seasonal": seasonal, "robust": robust})
    result.add_table("Components", table.head(500), include_in_report=False)
    result.add_table("Strengths", pl.DataFrame([{"Trend Strength": trend_strength, "Seasonal Strength": seasonal_strength, "Remainder SD": float(np.std(residual))}]))
    result.add_plot("decomposition", {}, title=f"STL Decomposition: {column}", data=table)
    result.summary = f"STL decomposition with period {period}; seasonal strength {seasonal_strength:.3f}."
    return result


def _future_index(series: pl.Series, horizon: int) -> list[int]:
    start = len(series)
    return list(range(start, start + horizon))


def _critical_value(level: float | None, df: int | None) -> float:
    probability = 1 - (1 - (level or 95) / 100) / 2
    if df is not None and df >= 1:
        return float(stats.t.ppf(probability, df))
    return float(stats.norm.ppf(probability))


def _forecast_intervals(
    series: pl.Series | np.ndarray,
    method: str,
    horizon: int,
    period: int | None,
    mean: np.ndarray,
    level: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    values = _values_array(series)
    steps = np.arange(1, horizon + 1, dtype=float)
    n = max(2, len(values))
    sd = float(np.nanstd(values, ddof=1))
    if method == "mean":
        half = _critical_value(level, n - 1) * sd * np.sqrt(1 + 1 / n)
        half = np.full(horizon, half)
    elif method == "drift":
        differences = np.diff(values)
        sd = float(np.std(differences, ddof=1))
        drift_n = max(1, n - 1)
        half = _critical_value(level, max(1, n - 2)) * sd * np.sqrt(steps * (1 + steps / drift_n))
    elif method == "snaive":
        period_value = max(1, int(period or 1))
        residuals = values[period_value:] - values[:-period_value]
        sd = float(np.std(residuals, ddof=1))
        half = _critical_value(level, max(1, len(residuals) - 1)) * sd * np.sqrt(np.floor((steps - 1) / period_value) + 1)
    else:
        differences = np.diff(values)
        sd = float(np.std(differences, ddof=1))
        half = _critical_value(level, max(1, n - 1)) * sd * np.sqrt(steps)
    return mean - half, mean + half


def _naive_forecast(series: pl.Series | np.ndarray, method: str, horizon: int, period: int | None):
    values = _values_array(series)
    if method == "mean":
        forecast = np.repeat(values.mean(), horizon)
    elif method == "drift":
        slope = (values[-1] - values[0]) / max(1, len(values) - 1)
        forecast = values[-1] + slope * np.arange(1, horizon + 1)
    elif method == "snaive":
        period = period or 1
        if len(values) < period:
            raise ValueError("Seasonal naive forecasting needs at least one full period.")
        forecast = np.array([values[-period + (i % period)] for i in range(horizon)])
    else:
        forecast = np.repeat(values[-1], horizon)
    return forecast


def _stl_forecast_values(
    series: pl.Series | np.ndarray,
    horizon: int,
    period: int | None,
    stl_window: int | None = None,
    robust: bool = False,
) -> tuple[np.ndarray, object]:
    from statsmodels.tsa.seasonal import STL

    if stl_window is not None:
        stl_window = int(stl_window)
        if stl_window < 3 or stl_window % 2 == 0:
            raise ValueError("STL seasonal window must be an odd integer of at least 3.")
    values_array = _values_array(series)
    period_value = period or max(2, len(values_array) // 4)
    seasonal_window = stl_window if stl_window is not None else 7
    outcome = STL(values_array, period=period_value, seasonal=seasonal_window, robust=robust).fit()
    trend = np.asarray(outcome.trend, dtype=float)
    seasonal = np.asarray(outcome.seasonal, dtype=float)
    slope = (trend[-1] - trend[0]) / max(1, len(trend) - 1)
    values = [
        trend[-1] + slope * (i + 1) + seasonal[-(period_value - (i % period_value))]
        for i in range(horizon)
    ]
    return np.asarray(values, dtype=float), outcome


def forecast(
    df: pl.DataFrame,
    column: str,
    method: str = "auto",
    period: int | None = None,
    horizon: int = 12,
    level: float | None = 95.0,
    order: tuple[int, int, int] = (1, 0, 0),
    seasonal_order: tuple[int, int, int, int] | None = None,
    manual_term: str = "none",
    backtest: int = 0,
    pulse: list[int] | None = None,
    step: list[int] | None = None,
    stl_window: int | None = None,
    robust: bool = False,
) -> AnalysisResult:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    series = _series(df, column)
    values = series.to_numpy()
    if len(series) < 8:
        raise ValueError("At least eight observations are recommended for forecasting.")
    if horizon < 1:
        raise ValueError("Forecast horizon must be at least one period.")
    if level is not None and not 0 < float(level) < 100:
        raise ValueError("Forecast confidence level must be between 0 and 100.")
    if stl_window is not None and (int(stl_window) < 3 or int(stl_window) % 2 == 0):
        raise ValueError("STL seasonal window must be an odd integer of at least 3.")
    method = method.lower()
    requested_method = method
    label = method
    model_info: list[tuple[str, object]] = []
    # Build intervention regressors over history (and future horizon).
    exog = None
    exog_future = None
    interventions = list(pulse or []) + list(step or [])
    if interventions:
        total = len(series) + horizon
        block = np.zeros((total, len(pulse or []) + len(step or [])))
        column_index = 0
        for position in pulse or []:
            if 0 <= int(position) < total:
                block[int(position), column_index] = 1.0
            column_index += 1
        for position in step or []:
            if 0 <= int(position) < total:
                block[int(position):, column_index] = 1.0
            column_index += 1
        exog = block[: len(series)]
        exog_future = block[len(series):]
    errors: list[str] = []
    auto_ets = None
    arima_aic = None
    if method in {"auto", "ets"}:
        try:
            model = ExponentialSmoothing(values, trend="add", seasonal="add" if period and len(series) >= 2 * period else None, seasonal_periods=period if period else None, initialization_method="estimated")
            fit = model.fit()
            forecast_values = np.asarray(fit.forecast(horizon), dtype=float)
            residuals = np.asarray(fit.resid, dtype=float)
            residual_sd = float(np.std(residuals, ddof=1))
            mean = forecast_values
            critical = _critical_value(level, max(1, len(residuals) - 1))
            half = critical * residual_sd * np.sqrt(np.arange(1, horizon + 1, dtype=float))
            lower = mean - half
            upper = mean + half
            model_info.append(("Model", "ETS (additive)"))
            model_info.append(("AIC", float(fit.aic)))
            model_info.append(("Residual SD", residual_sd))
            model_info.append(("Interval", "Approximate residual intervals"))
            label = "ETS"
            if method == "auto":
                auto_ets = (float(fit.aic), mean.copy(), lower.copy(), upper.copy(), list(model_info), label)
                method = "arima"
        except Exception as exc:
            errors.append(str(exc))
            if method == "ets":
                raise ValueError(f"ETS forecast failed: {exc}") from exc
            method = "arima"
    if method in {"arima", "manual", "auto"}:
        try:
            model = SARIMAX(values, order=order, seasonal_order=seasonal_order or (0, 0, 0, 0), exog=exog, trend=manual_term if manual_term in {"c", "t", "ct"} else "n")
            fit = model.fit(disp=False)
            prediction = fit.get_forecast(steps=horizon, exog=exog_future)
            mean = np.asarray(prediction.predicted_mean, dtype=float)
            conf = np.asarray(prediction.conf_int(alpha=1 - (level or 95) / 100), dtype=float)
            lower = conf[:, 0]
            upper = conf[:, 1]
            model_info.append(("Model", f"ARIMA{order}" + (f" x {seasonal_order}" if seasonal_order else "")))
            model_info.append(("AIC", float(fit.aic)))
            model_info.append(("BIC", float(fit.bic)))
            model_info.append(("Log likelihood", float(fit.llf)))
            label = "ARIMA"
            arima_aic = float(fit.aic)
            if interventions:
                names = [f"pulse[{p}]" for p in (pulse or [])] + [f"step[{s}]" for s in (step or [])]
                coefficient_rows = []
                param_names = list(getattr(fit.params, "index", range(len(fit.params))))
                for name, value in zip(param_names, np.asarray(fit.params)):
                    if name in names or (isinstance(name, str) and ("x1" in name or "x2" in name)):
                        coefficient_rows.append({"Intervention": name, "Coefficient": float(value)})
                if coefficient_rows:
                    model_info.append(("Interventions", len(coefficient_rows)))
                    fit.__dict__["_intervention_rows"] = coefficient_rows
        except Exception as exc:
            errors.append(str(exc))
            mean = _naive_forecast(series, "naive", horizon, period)
            lower, upper = _forecast_intervals(series, "naive", horizon, period, mean, level)
            model_info.append(("Model", "Naive fallback"))
            label = "Naive"
        if auto_ets is not None and (arima_aic is None or auto_ets[0] < arima_aic):
            _, mean, lower, upper, model_info, label = auto_ets
    elif method == "ets":
        pass
    elif method in {"mean", "drift", "naive", "snaive"}:
        mean = _naive_forecast(series, method, horizon, period)
        lower, upper = _forecast_intervals(series, method, horizon, period, mean, level)
        model_info.append(("Model", method.title()))
        model_info.append(("Interval", f"Approximate normal residual intervals ({level or 95:g}%)"))
        label = method.title()
    elif method == "stl":
        try:
            mean_values, outcome = _stl_forecast_values(series, horizon, period, stl_window, robust)
            mean = np.asarray(mean_values, dtype=float)
            residuals = np.asarray(outcome.resid, dtype=float)
            residual_sd = float(np.std(residuals, ddof=1))
            critical = _critical_value(level, max(1, len(residuals) - 1))
            half = critical * residual_sd * np.sqrt(np.arange(1, horizon + 1, dtype=float))
            lower = mean - half
            upper = mean + half
            model_info.append(("Model", "STL + seasonal naive"))
            model_info.append(("Interval", "Approximate residual intervals"))
            label = "STL"
        except Exception as exc:
            raise ValueError(f"STL forecast failed: {exc}") from exc
    else:
        raise ValueError(f"Unknown forecast method: {method}")

    future_index = _future_index(series, horizon)
    mean = np.asarray(mean, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    forecast_table = pl.DataFrame(
        {
            "Index": future_index,
            "Forecast": mean,
            "Lower": lower,
            "Upper": upper,
        }
    )
    actual_frame = pl.DataFrame({"Index": _x_values(series), "Actual": values})
    plot_frame = pl.concat(
        [
            actual_frame,
            pl.DataFrame({"Index": future_index, "Forecast": mean, "Lower": lower, "Upper": upper}),
        ],
        how="diagonal_relaxed",
    )
    result = AnalysisResult(
        title=f"Forecast: {column}",
        analysis_type="forecast",
        params={
            "column": column,
            "method": requested_method,
            "period": period,
            "horizon": horizon,
            "level": level,
            "order": list(order),
            "seasonal_order": list(seasonal_order or (0, 0, 0, 0)),
            "manual_term": manual_term,
            "backtest": backtest,
            "pulse": list(pulse or []),
            "step": list(step or []),
            "stl_window": stl_window,
            "robust": bool(robust),
        },
    )
    result.add_table("Forecast", forecast_table)
    result.add_table("Model", _metric_frame(model_info))
    result.add_plot("forecast", {"x": "Index", "actual": "Actual", "forecast": "Forecast", "lower": "Lower", "upper": "Upper"}, title=f"Forecast: {column}", data=plot_frame)
    summary = f"{label} forecast for {horizon} periods."
    if backtest and backtest > 0:
        try:
            error_rows = _backtest(series, requested_method, horizon, period, order, seasonal_order, int(backtest), pulse, step, manual_term, stl_window, robust)
            if error_rows:
                result.add_table("Backtest", pl.DataFrame(error_rows))
                summary += f" Rolling backtest over {len(error_rows)} windows; RMSE = {np.mean([row['RMSE'] for row in error_rows]):.4g}."
        except Exception:
            pass
    if errors and label in {"Naive", "Naive fallback"}:
        summary += " Model fitting failed; used a naive forecast."
    result.summary = summary
    return result


def _backtest(
    series: pl.Series,
    method: str,
    horizon: int,
    period: int | None,
    order,
    seasonal_order,
    windows: int,
    pulse: list[int] | None = None,
    step: list[int] | None = None,
    manual_term: str = "none",
    stl_window: int | None = None,
    robust: bool = False,
) -> list[dict[str, float]]:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    rows = []
    total = len(series)
    values = series.to_numpy()
    step_size = max(1, int(horizon))
    exog = None
    interventions = list(pulse or []) + list(step or [])
    if interventions:
        block = np.zeros((total, len(pulse or []) + len(step or [])))
        column_index = 0
        for position in pulse or []:
            if 0 <= int(position) < total:
                block[int(position), column_index] = 1.0
            column_index += 1
        for position in step or []:
            if 0 <= int(position) < total:
                block[int(position):, column_index] = 1.0
            column_index += 1
        exog = block
    windows = max(1, min(windows, max(1, (total - 6) // step_size)))
    for index in range(windows):
        cutoff = total - (windows - index) * step_size
        if cutoff < 6 or cutoff + step_size > total:
            continue
        train = values[:cutoff]
        test = values[cutoff:cutoff + step_size]
        if len(test) == 0:
            continue
        try:
            if method in {"auto", "ets"}:
                ets_prediction = None
                ets_aic = np.inf
                try:
                    model = ExponentialSmoothing(train, trend="add", seasonal="add" if period and len(train) >= 2 * period else None, seasonal_periods=period if period else None, initialization_method="estimated").fit()
                    ets_prediction = np.asarray(model.forecast(len(test)))
                    ets_aic = float(model.aic)
                except Exception:
                    if method == "ets":
                        continue
                if method == "ets":
                    predicted = ets_prediction
                else:
                    arima_prediction = None
                    arima_aic = np.inf
                    try:
                        train_exog = exog[:cutoff] if exog is not None else None
                        test_exog = exog[cutoff:cutoff + len(test)] if exog is not None else None
                        model = SARIMAX(
                            train,
                            order=order,
                            seasonal_order=seasonal_order or (0, 0, 0, 0),
                            exog=train_exog,
                            trend=manual_term if manual_term in {"c", "t", "ct"} else "n",
                        ).fit(disp=False)
                        arima_prediction = np.asarray(model.forecast(len(test), exog=test_exog))
                        arima_aic = float(model.aic)
                    except Exception:
                        pass
                    if ets_prediction is None and arima_prediction is None:
                        continue
                    predicted = ets_prediction if ets_aic <= arima_aic else arima_prediction
            elif method in {"mean", "drift", "naive", "snaive"}:
                predicted = _naive_forecast(train, method, len(test), period)
            elif method == "stl":
                predicted, _ = _stl_forecast_values(train, len(test), period, stl_window, robust)
            else:
                train_exog = exog[:cutoff] if exog is not None else None
                test_exog = exog[cutoff:cutoff + len(test)] if exog is not None else None
                model = SARIMAX(
                    train,
                    order=order,
                    seasonal_order=seasonal_order or (0, 0, 0, 0),
                    exog=train_exog,
                    trend=manual_term if manual_term in {"c", "t", "ct"} else "n",
                ).fit(disp=False)
                predicted = np.asarray(model.forecast(len(test), exog=test_exog))
        except Exception:
            continue
        actual = np.asarray(test, dtype=float)
        predicted = np.asarray(predicted, dtype=float)[: len(actual)]
        if len(predicted) != len(actual):
            continue
        error = actual - predicted
        nonzero = actual != 0
        mape = float(np.mean(np.abs(error[nonzero] / actual[nonzero])) * 100) if np.any(nonzero) else np.nan
        rows.append({"Window": index + 1, "Train N": len(train), "Test N": len(actual), "RMSE": float(np.sqrt(np.mean(error ** 2))), "MAE": float(np.mean(np.abs(error))), "MAPE": mape, "Bias": float(np.mean(error))})
    return rows
