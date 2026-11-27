from __future__ import annotations

import ast

from statstudio.core.formula_catalog import FORMULA_ENTRIES, entries_by_category
from statstudio.core.formulas import _functions, evaluate_formula, formula_to_series


def test_formula_catalog_entries_resolve_to_functions():
    available = set(_functions())
    for entry in FORMULA_ENTRIES:
        assert entry.name in available, entry.name
        ast.parse(entry.example, mode="eval")


def test_formula_catalog_includes_columns():
    grouped = entries_by_category(["x", "Revenue 2024"])
    assert grouped["Columns"][0][0] == "x"
    assert grouped["Columns"][1][1] == 'col("Revenue 2024")'


def test_formula_aliases(sample_frame):
    assert formula_to_series(sample_frame, 'max(col("x"), col("y"))').notna().all()
    assert formula_to_series(sample_frame, 'min(col("x"), col("y"))').notna().all()
    assert formula_to_series(sample_frame, 'pow(col("x"), 2)').notna().all()
    assert evaluate_formula(sample_frame, 'notmissing(col("x"))').all()
