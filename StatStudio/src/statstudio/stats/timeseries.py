from __future__ import annotations


import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from statstudio.stats.results import AnalysisResult


def _index_has_gaps(index: pd.DatetimeIndex) -> bool:
    if len(index) < 3:
        return False
    try:
        frequency = pd.infer_freq(index)
    except ValueError:
        frequency = None
    if frequency is not None:
        expected = pd.date_range(index.min(), index.max(), freq=frequency)
        return len(expected) != len(index)
    best: pd.DatetimeIndex | None = None
    for candidate in ("D", "B", "W", "MS", "QS", "YS", "h", "min", "s"):
        try:
            expected = pd.date_range(index.min(), index.max(), freq=candidate)
        except Exception:
            continue
        if len(expected) == 0:
            continue
        if set(index).issubset(set(expected)) and (best is None or len(expected) < len(best)):
            best = expected
    return best is not None and len(best) != len(index)


def _series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        raise KeyError(column)
    series = pd.to_numeric(df[column], errors="coerce")
    if isinstance(df.index, pd.DatetimeIndex):
        series.index = df.index
        if not series.index.is_monotonic_increasing:
            raise ValueError("The time index must be sorted in ascending order.")
        if series.index.has_duplicates:
            raise ValueError("The time index contains duplicate timestamps.")
        if series.isna().any():
            raise ValueError(
                "The time series contains missing values; impute or remove them before analysis."
            )
        if _index_has_gaps(series.index):
            raise ValueError(
                "The time index contains gaps; provide a complete, regular time series."
            )
        return series
    if series.isna().any():
        raise ValueError(
            "The time series contains missing values; impute or remove them before analysis."
        )
    series.index = pd.RangeIndex(len(series), name="Observation")
    return series


def _x_values(series: pd.Series) -> list:
    return [str(v) if isinstance(v, (pd.Timestamp, np.datetime64)) else v for v in series.index]


def time_series_summary(df: pd.DataFrame, column: str, period: int | None = None) -> AnalysisResult:
    series = _series(df, column)
    if len(series) < 2:
        raise ValueError("At least two observations are required.")
    differences = series.diff().dropna()
    table = pd.DataFrame(
        [
            {
                "Column": column,
                "N": len(series),
                "Start": str(series.index[0]),
                "End": str(series.index[-1]),
                "Mean": float(series.mean()),
                "Std Dev": float(series.std()),
                "Min": float(series.min()),
                "Max": float(series.max()),
                "First Difference Std Dev": float(differences.std()) if len(differences) else np.nan,
                "Period": period,
            }
        ]
    )
    result = AnalysisResult(title=f"Time Series Summary: {column}", analysis_type="ts_summary", params={"column": column, "period": period})
    result.add_table("Summary", table)
    line_frame = pd.DataFrame({"Index": _x_values(series), "Value": series.to_numpy()})
    result.add_plot("line", {"x": "Index", "y": "Value"}, title=f"Time Series: {column}", data=line_frame)
    result.summary = f"{len(series)} observations from {series.index[0]} to {series.index[-1]}."
    return result


def acf_pacf(df: pd.DataFrame, column: str, lags: int = 20) -> AnalysisResult:
    series = _series(df, column)
    if len(series) < 3:
        raise ValueError("At least three observations are required for ACF and PACF.")
    lags = max(1, min(lags, len(series) - 1))
    acf_values = acf(series, nlags=lags, fft=False)
    pacf_values = pacf(series, nlags=lags, method="ywm")
    acf_frame = pd.DataFrame(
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


def stationarity_tests(df: pd.DataFrame, column: str) -> AnalysisResult:
    series = _series(df, column)
    rows = []
    try:
        adf_result = adfuller(series, autolag="AIC")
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
        kpss_result = kpss(series, regression="c", nlags="auto")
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
    result.add_table("Tests", pd.DataFrame(rows))
    result.summary = "ADF tests the null of a unit root; KPSS tests the null of stationarity."
    return result


def decomposition(df: pd.DataFrame, column: str, period: int, model: str = "additive") -> AnalysisResult:
    series = _series(df, column)
    if period < 2:
        raise ValueError("Period must be at least 2.")
    if len(series) < 2 * period:
        raise ValueError("At least two full periods are required.")
    values = series.to_numpy(dtype=float)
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

    table = pd.DataFrame(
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
    df: pd.DataFrame,
    column: str,
    order: tuple[int, int, int] = (1, 1, 0),
    seasonal_order: tuple[int, int, int, int] | None = None,
    steps: int = 12,
) -> AnalysisResult:
    series = _series(df, column)
    if len(series) < 10:
        raise ValueError("At least ten observations are recommended for ARIMA.")
    try:
        model = ARIMA(series, order=order, seasonal_order=seasonal_order or (0, 0, 0, 0))
        fit = model.fit()
    except Exception as exc:
        raise ValueError(f"ARIMA fit failed: {exc}") from exc
    forecast = fit.get_forecast(steps=steps)
    mean = forecast.predicted_mean
    conf = forecast.conf_int()
    if isinstance(series.index, pd.DatetimeIndex) and len(series) > 1:
        freq = pd.infer_freq(series.index) or "D"
        future_index = pd.date_range(series.index[-1], periods=steps + 1, freq=freq)[1:]
    else:
        start = int(series.index[-1]) if not isinstance(series.index[-1], pd.Timestamp) else len(series)
        future_index = pd.RangeIndex(start + 1, start + 1 + steps, name="Observation")
    forecast_table = pd.DataFrame(
        {
            "Forecast": mean.to_numpy(),
            "CI Low": conf.iloc[:, 0].to_numpy(),
            "CI High": conf.iloc[:, 1].to_numpy(),
        },
        index=future_index,
    ).reset_index().rename(columns={"index": "Index"})
    actual_frame = pd.DataFrame({"Index": _x_values(series), "Actual": series.to_numpy()})
    plot_frame = pd.concat(
        [
            actual_frame,
            pd.DataFrame(
                {
                    "Index": [str(v) if isinstance(v, pd.Timestamp) else v for v in future_index],
                    "Forecast": mean.to_numpy(),
                    "CI Low": conf.iloc[:, 0].to_numpy(),
                    "CI High": conf.iloc[:, 1].to_numpy(),
                }
            ),
        ],
        ignore_index=True,
    )
    result = AnalysisResult(
        title=f"ARIMA Forecast: {column}",
        analysis_type="arima",
        params={"column": column, "order": list(order), "seasonal_order": list(seasonal_order or (0, 0, 0, 0)), "steps": steps},
    )
    result.add_table("Forecast", forecast_table)
    result.add_table(
        "Model Metrics",
        pd.DataFrame(
            [
                ("Order", str(order)),
                ("Seasonal order", str(seasonal_order or (0, 0, 0, 0))),
                ("AIC", fit.aic),
                ("BIC", fit.bic),
                ("N", len(series)),
            ],
            columns=["Metric", "Value"],
        ),
    )
    result.add_plot("forecast", {"x": "Index", "actual": "Actual", "forecast": "Forecast", "lower": "CI Low", "upper": "CI High"}, title=f"ARIMA Forecast: {column}", data=plot_frame)
    result.summary = f"ARIMA{order} forecast for {steps} periods. AIC = {fit.aic:.4g}."
    return result


def exponential_smoothing(
    df: pd.DataFrame,
    column: str,
    trend: str | None = "add",
    seasonal: str | None = None,
    period: int | None = None,
    steps: int = 12,
) -> AnalysisResult:
    series = _series(df, column)
    try:
        model = ExponentialSmoothing(
            series,
            trend=trend,
            seasonal=seasonal,
            seasonal_periods=period if seasonal else None,
            initialization_method="estimated",
        )
        fit = model.fit()
        forecast = fit.forecast(steps)
    except Exception as exc:
        raise ValueError(f"Exponential smoothing failed: {exc}") from exc
    frame = pd.DataFrame({"Index": [str(i) for i in forecast.index], "Forecast": forecast.to_numpy()})
    result = AnalysisResult(
        title=f"Exponential Smoothing: {column}",
        analysis_type="exponential_smoothing",
        params={"column": column, "trend": trend, "seasonal": seasonal, "period": period, "steps": steps},
    )
    result.add_table("Forecast", frame)
    result.add_table("Model Metrics", pd.DataFrame([("AIC", fit.aic), ("BIC", fit.bic), ("N", len(series))], columns=["Metric", "Value"]))
    result.summary = f"Forecast for {steps} periods; AIC = {fit.aic:.4g}."
    return result




def stl_decomposition(
    df: pd.DataFrame,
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
    try:
        outcome = STL(series, period=period, seasonal=seasonal, robust=robust).fit()
    except Exception as exc:
        raise ValueError(f"STL decomposition failed: {exc}") from exc
    table = pd.DataFrame(
        {
            "Index": _x_values(series),
            "Observed": series.to_numpy(),
            "Trend": outcome.trend.to_numpy(),
            "Seasonal": outcome.seasonal.to_numpy(),
            "Residual": outcome.resid.to_numpy(),
        }
    )
    trend_strength = max(0.0, 1 - float(np.var(outcome.resid)) / float(np.var(outcome.trend + outcome.resid))) if np.var(outcome.trend + outcome.resid) else np.nan
    seasonal_strength = max(0.0, 1 - float(np.var(outcome.resid)) / float(np.var(outcome.seasonal + outcome.resid))) if np.var(outcome.seasonal + outcome.resid) else np.nan
    result = AnalysisResult(title=f"STL Decomposition: {column}", analysis_type="stl", params={"column": column, "period": period, "seasonal": seasonal, "robust": robust})
    result.add_table("Components", table.head(500), include_in_report=False)
    result.add_table("Strengths", pd.DataFrame([{"Trend Strength": trend_strength, "Seasonal Strength": seasonal_strength, "Remainder SD": float(np.std(outcome.resid))}]))
    result.add_plot("decomposition", {}, title=f"STL Decomposition: {column}", data=table)
    result.summary = f"STL decomposition with period {period}; seasonal strength {seasonal_strength:.3f}."
    return result


def _future_index(series: pd.Series, horizon: int):
    if isinstance(series.index, pd.DatetimeIndex) and len(series) > 1:
        freq = pd.infer_freq(series.index) or "D"
        return pd.date_range(series.index[-1], periods=horizon + 1, freq=freq)[1:]
    last = series.index[-1]
    if isinstance(last, (int, np.integer)):
        start = int(last) + 1
    else:
        start = len(series) + 1
    return pd.RangeIndex(start, start + horizon, name="Observation")


def _critical_value(level: float | None, df: int | None) -> float:
    probability = 1 - (1 - (level or 95) / 100) / 2
    if df is not None and df >= 1:
        return float(stats.t.ppf(probability, df))
    return float(stats.norm.ppf(probability))


def _forecast_intervals(
    series: pd.Series,
    method: str,
    horizon: int,
    period: int | None,
    mean: pd.Series,
    level: float | None,
) -> tuple[pd.Series, pd.Series]:
    steps = np.arange(1, horizon + 1, dtype=float)
    n = max(2, len(series))
    sd = float(np.nanstd(np.asarray(series, dtype=float), ddof=1))
    if method == "mean":
        half = _critical_value(level, n - 1) * sd * np.sqrt(1 + 1 / n)
        half = np.full(horizon, half)
    elif method == "drift":
        differences = series.diff().dropna()
        sd = float(differences.std(ddof=1))
        drift_n = max(1, n - 1)
        half = _critical_value(level, max(1, n - 2)) * sd * np.sqrt(steps * (1 + steps / drift_n))
    elif method == "snaive":
        period_value = max(1, int(period or 1))
        residuals = (series - series.shift(period_value)).dropna()
        sd = float(residuals.std(ddof=1))
        half = _critical_value(level, max(1, len(residuals) - 1)) * sd * np.sqrt(np.floor((steps - 1) / period_value) + 1)
    else:
        differences = series.diff().dropna()
        sd = float(differences.std(ddof=1))
        half = _critical_value(level, max(1, n - 1)) * sd * np.sqrt(steps)
    return mean - half, mean + half


def _naive_forecast(series: pd.Series, method: str, horizon: int, period: int | None):
    values = series.to_numpy(dtype=float)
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
    series: pd.Series,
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
    period_value = period or max(2, len(series) // 4)
    outcome = STL(series, period=period_value, seasonal=stl_window, robust=robust).fit()
    trend = outcome.trend
    seasonal = outcome.seasonal
    slope = (trend.iloc[-1] - trend.iloc[0]) / max(1, len(trend) - 1)
    values = [
        trend.iloc[-1] + slope * (i + 1) + seasonal.iloc[-(period_value - (i % period_value))]
        for i in range(horizon)
    ]
    return np.asarray(values, dtype=float), outcome


def forecast(
    df: pd.DataFrame,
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
            model = ExponentialSmoothing(series, trend="add", seasonal="add" if period and len(series) >= 2 * period else None, seasonal_periods=period if period else None, initialization_method="estimated")
            fit = model.fit()
            forecast_values = np.asarray(fit.forecast(horizon))
            residuals = np.asarray(fit.resid, dtype=float)
            residual_sd = float(np.std(residuals, ddof=1))
            mean = pd.Series(forecast_values, index=_future_index(series, horizon))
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
            model = SARIMAX(series, order=order, seasonal_order=seasonal_order or (0, 0, 0, 0), exog=exog, trend=manual_term if manual_term in {"c", "t", "ct"} else "n")
            fit = model.fit(disp=False)
            prediction = fit.get_forecast(steps=horizon, exog=exog_future)
            mean = prediction.predicted_mean
            conf = prediction.conf_int(alpha=1 - (level or 95) / 100)
            lower = conf.iloc[:, 0]
            upper = conf.iloc[:, 1]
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
            mean = pd.Series(_naive_forecast(series, "naive", horizon, period), index=_future_index(series, horizon))
            lower, upper = _forecast_intervals(series, "naive", horizon, period, mean, level)
            model_info.append(("Model", "Naive fallback"))
            label = "Naive"
        if auto_ets is not None and (arima_aic is None or auto_ets[0] < arima_aic):
            _, mean, lower, upper, model_info, label = auto_ets
    elif method == "ets":
        pass
    elif method in {"mean", "drift", "naive", "snaive"}:
        mean = pd.Series(_naive_forecast(series, method, horizon, period), index=_future_index(series, horizon))
        lower, upper = _forecast_intervals(series, method, horizon, period, mean, level)
        model_info.append(("Model", method.title()))
        model_info.append(("Interval", f"Approximate normal residual intervals ({level or 95:g}%)"))
        label = method.title()
    elif method == "stl":
        try:
            future_index = _future_index(series, horizon)
            mean_values, outcome = _stl_forecast_values(series, horizon, period, stl_window, robust)
            mean = pd.Series(mean_values, index=future_index)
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
    mean = pd.Series(np.asarray(mean, dtype=float), index=future_index)
    lower = pd.Series(np.asarray(lower, dtype=float), index=future_index)
    upper = pd.Series(np.asarray(upper, dtype=float), index=future_index)
    forecast_table = pd.DataFrame(
        {
            "Index": [str(v) if isinstance(v, pd.Timestamp) else v for v in future_index],
            "Forecast": mean.to_numpy(),
            "Lower": lower.to_numpy(),
            "Upper": upper.to_numpy(),
        }
    )
    actual_frame = pd.DataFrame({"Index": _x_values(series), "Actual": series.to_numpy()})
    plot_frame = pd.concat(
        [
            actual_frame,
            pd.DataFrame({"Index": [str(v) if isinstance(v, pd.Timestamp) else v for v in future_index], "Forecast": mean.to_numpy(), "Lower": lower.to_numpy(), "Upper": upper.to_numpy()}),
        ],
        ignore_index=True,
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
    result.add_table("Model", pd.DataFrame(model_info, columns=["Metric", "Value"]))
    result.add_plot("forecast", {"x": "Index", "actual": "Actual", "forecast": "Forecast", "lower": "Lower", "upper": "Upper"}, title=f"Forecast: {column}", data=plot_frame)
    summary = f"{label} forecast for {horizon} periods."
    if backtest and backtest > 0:
        try:
            error_rows = _backtest(series, requested_method, horizon, period, order, seasonal_order, int(backtest), pulse, step, manual_term, stl_window, robust)
            if error_rows:
                result.add_table("Backtest", pd.DataFrame(error_rows))
                summary += f" Rolling backtest over {len(error_rows)} windows; RMSE = {pd.DataFrame(error_rows)['RMSE'].mean():.4g}."
        except Exception:
            pass
    if errors and label in {"Naive", "Naive fallback"}:
        summary += " Model fitting failed; used a naive forecast."
    result.summary = summary
    return result


def _backtest(
    series: pd.Series,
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
        train = series.iloc[:cutoff]
        test = series.iloc[cutoff:cutoff + step_size]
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
        actual = test.to_numpy(dtype=float)
        predicted = np.asarray(predicted, dtype=float)[: len(actual)]
        if len(predicted) != len(actual):
            continue
        error = actual - predicted
        nonzero = actual != 0
        mape = float(np.mean(np.abs(error[nonzero] / actual[nonzero])) * 100) if np.any(nonzero) else np.nan
        rows.append({"Window": index + 1, "Train N": len(train), "Test N": len(actual), "RMSE": float(np.sqrt(np.mean(error ** 2))), "MAE": float(np.mean(np.abs(error))), "MAPE": mape, "Bias": float(np.mean(error))})
    return rows
