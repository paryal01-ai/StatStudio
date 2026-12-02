from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from statstudio.core import scripting
from statstudio.stats import custom_doe, doe


def _put(table, name, values):
    if isinstance(values, pl.Expr):
        values = table.data.select(values.alias(name))[name]
    if name in table.columns:
        table.replace_column(name, values)
    else:
        table.add_column(name, values)


def _factors():
    return [
        custom_doe.CustomFactor("Temperature", role="continuous", low=160, high=200, units="C"),
        custom_doe.CustomFactor("Time", role="continuous", low=10, high=20, units="min"),
        custom_doe.CustomFactor("Material", role="categorical", levels=["A", "B", "C"]),
    ]


def _spec(**kwargs):
    factors = kwargs.pop("factors", _factors())
    defaults = dict(
        factors=factors,
        responses=[custom_doe.ResponseSpec("Strength", goal="Maximize")],
        terms=custom_doe.default_terms(factors, include_quadratic=False),
        criterion="D",
        runs=16,
        randomize=True,
        seed=7,
        starts=3,
    )
    defaults.update(kwargs)
    return custom_doe.CustomDesignSpec(**defaults)


def test_custom_design_supports_categorical_and_blocks():
    table = custom_doe.build_custom_design(_spec(block_size=4))
    assert table.metadata["design"]["design_type"] == "Custom"
    assert {"Temperature", "Time", "Material", "Strength", "Block"} <= set(table.columns)
    assert set(table.data["Material"]) == {"A", "B", "C"}
    assert table.data["Strength"].isna().all()
    assert set(table.data["Block"]) == {"Block 1", "Block 2", "Block 3", "Block 4"}
    assert table.data["Block"].value_counts()["count"].n_unique() == 1
    evaluation = table.metadata["design"]["evaluation"]
    assert evaluation["rank"] == evaluation["design_columns"]
    assert evaluation["d_efficiency"] > 0


def test_custom_design_criteria_are_consistent():
    factors = [
        custom_doe.CustomFactor("A", role="continuous", low=0, high=10),
        custom_doe.CustomFactor("B", role="continuous", low=0, high=10),
    ]
    designs = {}
    for criterion in ("D", "A", "I"):
        designs[criterion] = custom_doe.build_custom_design(
            _spec(factors=factors, criterion=criterion, runs=8)
        )
    evaluations = {name: custom_doe.evaluate_custom_design(table) for name, table in designs.items()}
    assert evaluations["D"]["d_efficiency"] >= evaluations["A"]["d_efficiency"]
    assert evaluations["D"]["d_efficiency"] >= evaluations["I"]["d_efficiency"]
    assert evaluations["A"]["a_criterion"] <= evaluations["D"]["a_criterion"]
    assert evaluations["A"]["a_criterion"] <= evaluations["I"]["a_criterion"]
    assert evaluations["I"]["i_criterion"] <= evaluations["D"]["i_criterion"]
    assert evaluations["I"]["i_criterion"] <= evaluations["A"]["i_criterion"]


def test_custom_design_linear_constraint():
    factors = [
        custom_doe.CustomFactor("A", role="continuous", low=0, high=10),
        custom_doe.CustomFactor("B", role="continuous", low=0, high=10),
    ]
    constraint = custom_doe.LinearConstraint({"A": 1.0, "B": 1.0}, "<=", 12.0)
    table = custom_doe.build_custom_design(
        _spec(factors=factors, constraints=[constraint], runs=8, terms=["A", "B", "A*B"])
    )
    assert ((table.data["A"] + table.data["B"]) <= 12 + 1e-9).all()


def test_custom_design_blocking_factor():
    factors = [
        custom_doe.CustomFactor("A", role="continuous", low=0, high=10),
        custom_doe.CustomFactor("B", role="categorical", levels=["x", "y"]),
        custom_doe.CustomFactor("Batch", role="blocking", levels=["Batch 1", "Batch 2"]),
    ]
    table = custom_doe.build_custom_design(_spec(factors=factors, runs=12, terms=["A", "B", "A*B"]))
    assert "Batch" in table.columns
    assert set(table.data["Batch"]) == {"Batch 1", "Batch 2"}
    assert table.metadata["design"]["block_name"] == "Batch"
    assert custom_doe.evaluate_custom_design(table)["rank"] == 5


def test_custom_design_analysis_with_categorical_and_blocks():
    table = custom_doe.build_custom_design(_spec(block_size=4))
    rng = np.random.default_rng(11)
    material = pl.col("Material")
    _put(
        table,
        "Strength",
        50
        + 0.2 * (table.data["Temperature"] - 180)
        - 0.5 * (table.data["Time"] - 15)
        + pl.when(material == "B").then(2.0).when(material == "C").then(-1.0).otherwise(0.0)
        + pl.Series(rng.normal(0, 0.2, len(table))),
    )
    result = custom_doe.analyze_custom_design(table, "Strength")
    assert result.analysis_type == "custom_doe_analysis"
    assert result.tables[0].title == "Model Coefficients"
    assert any(table.title == "ANOVA" for table in result.tables)
    assert any(plot.kind == "doe_pareto" for plot in result.plots)
    assert any(plot.kind == "profiler" for plot in result.plots)
    assert doe.design_diagnostics(table).summary.startswith("Custom D-optimal")


def test_custom_design_script_replays_design():
    spec = _spec(block_size=4)
    table = custom_doe.build_custom_design(spec)
    code = scripting.operation_code("custom_design", {"spec": spec.to_dict()}, [], "Replay")
    namespace = {"_tables": {}}
    exec(code, namespace)
    replayed = namespace["_tables"]["Replay"]
    assert replayed.name == "Replay"
    assert replayed.data.shape == table.data.shape
    assert replayed.data["Temperature"].tolist() == table.data["Temperature"].tolist()
    assert replayed.data["Material"].tolist() == table.data["Material"].tolist()


def test_custom_design_rejects_too_few_runs_and_bad_constraints():
    factors = [custom_doe.CustomFactor("A", role="continuous", low=0, high=1)]
    with pytest.raises(ValueError, match="optimal runs"):
        custom_doe.build_custom_design(_spec(factors=factors, runs=1, terms=["A", "A^2"]))
    constraint = custom_doe.LinearConstraint({"Missing": 1.0}, "<=", 1.0)
    with pytest.raises(ValueError, match="continuous factors"):
        custom_doe.build_custom_design(_spec(constraints=[constraint], runs=12))


def test_standard_order_and_replicate_points():
    factors = [
        custom_doe.CustomFactor("A", role="continuous", low=0, high=10),
        custom_doe.CustomFactor("B", role="continuous", low=0, high=10),
    ]
    table = custom_doe.build_custom_design(
        _spec(factors=factors, terms=["A", "B", "A*B"], runs=8, replicate_runs=2)
    )
    assert sorted(table.data["Std Order"]) == list(range(1, len(table) + 1))
    assert table.data["Run Order"].tolist() == list(range(1, len(table) + 1))
    assert (table.data["Std Order"] != table.data["Run Order"]).any()
    assert (table.data["Point Type"] == "Replicate").sum() == 2
    assert table.data["Replicate"].max() >= 2


def test_categorical_effect_coding():
    factors = [custom_doe.CustomFactor("C", role="categorical", levels=["A", "B", "C"])]
    matrix, labels = custom_doe._model_matrix(
        [{"C": "A"}, {"C": "B"}, {"C": "C"}],
        factors,
        ["C"],
    )
    assert labels == ["Intercept", "C[A]", "C[B]"]
    assert matrix[:, 1].tolist() == [1.0, 0.0, -1.0]
    assert matrix[:, 2].tolist() == [0.0, 1.0, -1.0]
    assert np.allclose(matrix[:, 1:].sum(axis=0), 0.0)


def test_custom_analysis_lack_of_fit_and_tools():
    factors = [
        custom_doe.CustomFactor("A", role="continuous", low=0, high=10),
        custom_doe.CustomFactor("B", role="continuous", low=0, high=10),
    ]
    table = custom_doe.build_custom_design(
        _spec(factors=factors, terms=["A", "B", "A*B", "A^2", "B^2"], runs=8, replicate_runs=2)
    )
    rng = np.random.default_rng(1)
    _put(table, "Strength", 1 + 2 * table.data["A"] + table.data["B"] + pl.Series(rng.normal(0, 1, len(table))))
    result = custom_doe.analyze_custom_design(table, "Strength")
    assert any(item.title == "Lack of Fit" for item in result.tables)
    assert "Effect" not in result.tables[0].frame.columns
    profiler = custom_doe.prediction_profiler(table, "Strength", points=5)
    assert profiler.analysis_type == "custom_prediction_profiler"
    assert profiler.tables
    simulated = custom_doe.simulate_response(table, "Strength", simulations=50, seed=2)
    assert simulated.analysis_type == "custom_response_simulation"
    assert simulated.tables
    simulated_runs = next(item for item in simulated.tables if item.title == "Simulated Runs (first 200)")
    assert simulated_runs.include_in_report is False
    assert "Simulated Runs (first 200)" not in simulated.to_html(include_plots=False)


def test_custom_block_intercept_matches_reported_inference():
    table = custom_doe.build_custom_design(_spec(block_size=4))
    rng = np.random.default_rng(23)
    offsets = {"Block 1": -3.0, "Block 2": 1.0, "Block 3": 4.0, "Block 4": -2.0}
    _put(
        table,
        "Strength",
        50
        + 0.2 * (table.data["Temperature"] - 180)
        - 0.5 * (table.data["Time"] - 15)
        + table.data["Block"].replace_strict(offsets)
        + pl.Series(rng.normal(0, 0.2, len(table))),
    )
    result = custom_doe.analyze_custom_design(table, "Strength")
    model = result.models["custom_design_model"]
    coefficients = result.tables[0].frame.set_index("Term")
    intercept = coefficients.loc["Intercept"]
    assert intercept["Estimate"] == pytest.approx(float(model.params[0]))
    assert intercept["t"] == pytest.approx(float(model.tvalues[0]))
    assert intercept["p-value"] == pytest.approx(float(model.pvalues[0]))
    prediction = next(plot for plot in result.plots if plot.kind == "actual_predicted")
    assert np.allclose(prediction.data["Predicted"], model.fittedvalues)


def test_custom_design_evaluation_aligns_blocks_when_rows_are_incomplete():
    table = custom_doe.build_custom_design(_spec(block_size=4))
    table.set_cells([(table.row_ids()[0], "Temperature", None)], parse=False)
    evaluation = custom_doe.evaluate_custom_design(table)
    assert evaluation["rank"] > 0
    assert evaluation["model_columns"] > 0


def test_custom_design_evaluation_rejects_undeclared_categorical_levels():
    table = custom_doe.build_custom_design(_spec(block_size=4))
    table.set_cells([(table.row_ids()[0], "Material", "Z")], parse=False)
    with pytest.raises(ValueError, match="undeclared level"):
        custom_doe.evaluate_custom_design(table)
