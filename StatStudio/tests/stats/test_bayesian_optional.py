from __future__ import annotations

import sys

import pandas as pd
import pytest

from statstudio.stats import bayesian


def test_missing_pymc_backend_has_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "pymc", None)
    frame = pd.DataFrame({"x": range(10), "y": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]})
    with pytest.raises(ValueError, match="PyMC"):
        bayesian.bayesian_linear_regression(frame, "y", ["x"], draws=100, tune=100, chains=1)
