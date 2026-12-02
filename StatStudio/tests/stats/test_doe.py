from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from statstudio.stats import doe


def _put(table, name, values):
    if name in table.columns:
        table.replace_column(name, values)
    else:
        table.add_column(name, values)


@pytest.fixture
def factors():
    return [doe.Factor("Temp", 100, 200, "C"), doe.Factor("Time", 10, 30, "min"), doe.Factor("Conc", 1, 5, "%")]


def _with_response(table):
    rng = np.random.default_rng(3)
    _put(
        table,
        "Response",
        10
        + 0.5 * table.data["Temp"]
        + 2 * table.data["Time"]
        + pl.Series(rng.normal(0, 2, len(table))),
    )
    return table


def test_full_factorial(factors):
    table = doe.full_factorial(factors, replicates=1, center_points=2)
    assert table.shape[0] == 10
    assert table.metadata["design"]["design_type"] == "Full Factorial"
    assert {"Temp", "Time", "Conc", "Run Order"} <= set(table.columns)


def test_fractional_factorial(factors):
    table = doe.fractional_factorial(factors, resolution="Auto", center_points=1)
    assert table.shape[0] == 5
    assert table.metadata["design"]["resolution"] in {"III", "IV"}
    assert table.metadata["design"]["generators"]


def test_screening(factors):
    table = doe.screening_design(factors, runs=8, center_points=1)
    assert table.shape[0] == 9
    assert table.metadata["design"]["design_type"] == "Plackett-Burman Screening"
    classic = doe.screening_design(factors, runs=12)
    assert classic.shape[0] == 12


def test_response_surface_designs(factors):
    ccd = doe.central_composite(factors, center_points=4)
    assert ccd.shape[0] == 8 + 6 + 4
    bbd = doe.box_behnken(factors, center_points=3)
    assert bbd.shape[0] == 12 + 3


def test_analyze_design(factors):
    table = _with_response(doe.central_composite(factors, center_points=4))
    result = doe.analyze_design(table, "Response", order=2, optimize="max")
    assert result.tables
    assert any(plot.kind == "doe_pareto" for plot in result.plots)
    assert any(plot.kind == "doe_contour" for plot in result.plots)
    assert any(plot.kind == "doe_surface" for plot in result.plots)
    assert any("Predicted Response" in table.frame.columns for table in result.tables)
    predicted, _ = doe.predict_response(table, "Response", 2, {"Temp": 150, "Time": 20, "Conc": 3})
    assert predicted > 0


def test_fractional_analysis(factors):
    table = _with_response(doe.fractional_factorial(factors, resolution="Auto", center_points=1))
    result = doe.analyze_design(table, "Response", order=1)
    assert result.tables


def test_two_level_design_skips_aliased_quadratics(factors):
    table = _with_response(doe.full_factorial(factors, replicates=1, center_points=0))
    result = doe.analyze_design(table, "Response", order=2)
    coefficients = next(item.frame for item in result.tables if item.title == "Model Coefficients")
    assert not coefficients["Term"].str.contains(r"\*\*2").any()


def test_block_effect_is_not_reported(factors):
    table = _with_response(doe.full_factorial(factors, replicates=2, center_points=0))
    table = doe.assign_blocks(table, 2)
    result = doe.analyze_design(table, "Response", order=1)
    coefficients = next(item.frame for item in result.tables if item.title == "Model Coefficients")
    block = coefficients.filter(coefficients["Term"].str.contains("Block"))
    if not block.empty:
        assert block["Effect"].isna().all()
