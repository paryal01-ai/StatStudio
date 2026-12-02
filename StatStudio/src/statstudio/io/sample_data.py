from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl

from statstudio.core.table import DataTable

_SAMPLE_NAMES = ["Manufacturing", "Gage R&R", "Predictive", "Survival", "Time Series", "Custom DOE"]


def sample_names() -> list[str]:
    return list(_SAMPLE_NAMES)


def _manufacturing() -> DataTable:
    rng = np.random.default_rng(11)
    n = 240
    batch = np.repeat([f"Batch {i}" for i in range(1, 13)], 20)
    dates = [date(2024, 1, 1) + timedelta(days=index) for index in range(n)]
    machine = rng.choice(["M1", "M2", "M3"], n)
    operator = rng.choice(["A. Lee", "B. Ortiz", "C. Khan"], n)
    temperature = rng.normal(180, 8, n)
    pressure = rng.normal(60, 4, n) + 0.05 * (temperature - 180)
    speed = rng.normal(120, 10, n)
    strength = 40 + 0.12 * temperature + 0.25 * pressure - 0.08 * speed + rng.normal(0, 2.0, n)
    defects = rng.poisson(
        np.clip(0.4 + 0.03 * np.sqrt(np.abs(temperature - 180)) - 0.01 * (pressure - 60), 0.05, 5.0), n
    )
    frame = pl.DataFrame(
        {
            "Batch": batch.tolist(),
            "Date": dates,
            "Machine": machine.tolist(),
            "Operator": operator.tolist(),
            "Temperature": np.round(temperature, 2).tolist(),
            "Pressure": np.round(pressure, 2).tolist(),
            "Speed": np.round(speed, 2).tolist(),
            "Strength": np.round(strength, 3).tolist(),
            "Defects": defects.tolist(),
        }
    )
    table = DataTable(frame, name="Manufacturing")
    table.specs["Batch"].modeling_type = "nominal"
    table.specs["Machine"].modeling_type = "nominal"
    table.specs["Operator"].modeling_type = "nominal"
    return table


def _gage() -> DataTable:
    rng = np.random.default_rng(21)
    parts = np.repeat(np.arange(1, 11), 6)
    operators = np.tile(np.repeat(["Op 1", "Op 2", "Op 3"], 2), 10)
    true_value = parts * 1.5
    measurement = true_value + rng.normal(0, 0.35, len(parts)) + (operators == "Op 2") * 0.2
    frame = pl.DataFrame(
        {
            "Part": parts.tolist(),
            "Operator": operators.tolist(),
            "Measurement": np.round(measurement, 3).tolist(),
        }
    )
    table = DataTable(frame, name="Gage R&R")
    table.specs["Part"].modeling_type = "nominal"
    table.specs["Operator"].modeling_type = "nominal"
    return table


def _predictive() -> DataTable:
    rng = np.random.default_rng(31)
    n = 300
    age = rng.normal(45, 12, n)
    income = rng.normal(60000, 15000, n)
    tenure = rng.exponential(6, n)
    churn_score = 0.03 * age - 0.00002 * income - 0.4 * tenure + rng.normal(0, 1.0, n)
    churn = (churn_score > np.median(churn_score)).astype(int)
    revenue = 200 + 0.5 * income / 100 + 12 * tenure + rng.normal(0, 40, n)
    frame = pl.DataFrame(
        {
            "Age": np.round(age, 1).tolist(),
            "Income": np.round(income, 0).tolist(),
            "Tenure": np.round(tenure, 2).tolist(),
            "Churn": churn.tolist(),
            "Revenue": np.round(revenue, 2).tolist(),
        }
    )
    table = DataTable(frame, name="Predictive")
    table.specs["Churn"].modeling_type = "nominal"
    return table


def _survival() -> DataTable:
    rng = np.random.default_rng(41)
    n = 200
    group = rng.choice(["Treatment", "Control"], n)
    rate = np.where(group == "Treatment", 0.06, 0.10)
    time = np.round(rng.exponential(1 / rate, n), 2) + 0.5
    censor_time = rng.uniform(5, 25, n)
    event = (time <= censor_time).astype(int)
    observed = np.minimum(time, censor_time)
    frame = pl.DataFrame(
        {
            "Time": np.round(observed, 2).tolist(),
            "Event": event.tolist(),
            "Group": group.tolist(),
        }
    )
    table = DataTable(frame, name="Survival")
    table.specs["Group"].modeling_type = "nominal"
    return table


def _time_series() -> DataTable:
    rng = np.random.default_rng(51)
    n = 180
    dates = [date(2023, 1, 1) + timedelta(days=index) for index in range(n)]
    trend = 100 + 0.15 * np.arange(n)
    season = 6 * np.sin(2 * np.pi * np.arange(n) / 7)
    noise = rng.normal(0, 2.0, n)
    sales = trend + season + noise
    frame = pl.DataFrame({"Date": dates, "Sales": np.round(sales, 2).tolist()})
    return DataTable(frame, name="Time Series")


def _custom_doe() -> DataTable:
    from statstudio.stats import custom_doe

    factors = [
        custom_doe.CustomFactor("Temperature", role="continuous", low=160, high=200, units="C"),
        custom_doe.CustomFactor("Time", role="continuous", low=10, high=20, units="min"),
        custom_doe.CustomFactor("Material", role="categorical", levels=["A", "B", "C"]),
    ]
    spec = custom_doe.CustomDesignSpec(
        factors=factors,
        responses=[
            custom_doe.ResponseSpec("Strength", goal="Maximize", lower=40, upper=70, units="MPa"),
            custom_doe.ResponseSpec("Defects", goal="Minimize", lower=0, upper=8),
        ],
        terms=custom_doe.default_terms(factors),
        criterion="D",
        runs=18,
        block_size=6,
        seed=17,
        starts=1,
        name="Custom DOE",
    )
    table = custom_doe.build_custom_design(spec)
    rng = np.random.default_rng(77)
    temp = table.data["Temperature"].to_numpy()
    time = table.data["Time"].to_numpy()
    material = table.data["Material"].cast(pl.Utf8).to_numpy()
    material_effect = np.where(material == "B", 2.0, np.where(material == "C", -1.5, 0.0))
    strength = 50 + 0.20 * (temp - 180) - 0.55 * (time - 15) + material_effect
    strength += 0.02 * (temp - 180) * (time - 15) + rng.normal(0, 0.8, len(table))
    defects = 3.0 - 0.035 * (temp - 180) + 0.08 * (time - 15) - 0.4 * material_effect
    defects = np.clip(defects + rng.normal(0, 0.3, len(table)), 0, None)
    table.replace_column("Strength", np.round(strength, 3).tolist())
    table.replace_column("Defects", np.round(defects, 2).tolist())
    for name in ("Strength", "Defects"):
        table.specs[name].modeling_type = "continuous"
    table.name = "Custom DOE"
    return table


_BUILDERS = {
    "Manufacturing": _manufacturing,
    "Gage R&R": _gage,
    "Predictive": _predictive,
    "Survival": _survival,
    "Time Series": _time_series,
    "Custom DOE": _custom_doe,
}


def load_sample(name: str) -> DataTable:
    builder = _BUILDERS.get(name)
    if builder is None:
        raise KeyError(name)
    return builder()
