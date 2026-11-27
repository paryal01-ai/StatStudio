from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261123
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def simulate() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    n = 120
    row_id = np.arange(1, n + 1)
    part = np.repeat(np.arange(1, 11), 12)
    operator = np.tile(np.repeat(["OP1", "OP2", "OP3"], 4), 10)
    replicate = np.tile(np.arange(1, 5), 30)
    subgroup = np.repeat(np.arange(1, 25), 5)

    machine = np.array(["M1"] * 40 + ["M2"] * 40 + ["M3"] * 40)
    group = np.array(["A"] * 40 + ["B"] * 40 + ["C"] * 40)
    shift = np.array(["Day"] * 60 + ["Night"] * 60)
    rng.shuffle(machine)
    rng.shuffle(group)
    rng.shuffle(shift)

    batch = np.array([f"B{(value - 1) // 2 + 1}" for value in part])

    x1 = rng.normal(50, 10, n)
    x2 = rng.normal(20, 5, n)
    x3 = rng.normal(0, 1, n)
    group_effect = pd.Series(group).map({"A": 0, "B": 4, "C": 8}).to_numpy()
    machine_effect = pd.Series(machine).map({"M1": 0, "M2": 2, "M3": -2}).to_numpy()
    y = 3 + 0.8 * x1 - 0.4 * x2 + 0.5 * x3 + group_effect + machine_effect + rng.normal(0, 3, n)

    part_effect = (part - 5.5) * 0.8
    operator_effect = pd.Series(operator).map({"OP1": -1, "OP2": 0, "OP3": 1}).to_numpy()
    measure = 25 + part_effect + operator_effect + rng.normal(0, 1.0, n)
    spc_measure = 25 + 0.12 * (subgroup - 12.5) + rng.normal(0, 2.0, n)

    sample_size = np.full(n, 50)
    defectives = rng.binomial(sample_size, 0.08)
    defects = rng.poisson(4, n)
    defect_probability = 1 / (
        1 + np.exp(-(-2 + 0.035 * (x1 - 50) + 0.02 * x2 + 0.3 * (group == "C") + 0.2 * (shift == "Night")))
    )
    defect = rng.binomial(1, defect_probability)
    category = rng.choice(["Scratch", "Dent", "Crack", "Stain", "Other"], n, p=[0.35, 0.25, 0.18, 0.12, 0.10])
    rating = np.clip(np.rint(3 + 0.08 * (measure - 25) + rng.normal(0, 0.6, n)), 1, 5).astype(int)

    base_survival = np.exp(3.3 - 0.22 * (group == "B") - 0.45 * (group == "C") + 0.01 * (x1 - 50))
    surv_time = np.minimum(rng.exponential(base_survival), 80)
    event = (surv_time < rng.exponential(40, n)).astype(int)
    cause = np.where(event == 0, 0, np.where(rng.random(n) < 0.75, 1, 2))
    life_time = rng.weibull(2.0, n) * 500 + 1
    censor = rng.binomial(1, 0.3, n)
    failure = 1 - censor

    ts_index = np.arange(1, n + 1)
    ts_value = 100 + 0.25 * ts_index + 8 * np.sin(2 * np.pi * ts_index / 12) + rng.normal(0, 2.0, n)
    ml_y = y + rng.normal(0, 1.0, n)

    x_missing = x1.copy()
    x_missing[:3] = np.nan
    y_missing = y.copy()
    y_missing[:2] = np.nan
    phase = np.where(subgroup <= 12, "Before", "After")
    nesting = [f"{op}-{prt}" for op, prt in zip(operator, part)]

    return pd.DataFrame(
        {
            "row_id": row_id,
            "part": part,
            "operator": operator,
            "replicate": replicate,
            "subgroup": subgroup,
            "machine": machine,
            "shift": shift,
            "group": group,
            "batch": batch,
            "nesting": nesting,
            "phase": phase,
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "y": y,
            "measure": measure,
            "spc_measure": spc_measure,
            "sample_size": sample_size,
            "defectives": defectives,
            "defects": defects,
            "defect": defect,
            "category": category,
            "rating": rating,
            "surv_time": surv_time,
            "event": event,
            "cause": cause,
            "life_time": life_time,
            "censor": censor,
            "failure": failure,
            "ts_index": ts_index,
            "ts_value": ts_value,
            "ml_y": ml_y,
            "x_missing": x_missing,
            "y_missing": y_missing,
        }
    )


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    frame = simulate()
    frame.to_csv(DATA / "master.csv", index=False)
    print(f"Wrote {len(frame)} rows and {len(frame.columns)} columns to {DATA / 'master.csv'}")


if __name__ == "__main__":
    main()
