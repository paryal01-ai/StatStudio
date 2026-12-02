from __future__ import annotations

import polars as pl

from statstudio.plots.registry import build_figure
from statstudio.stats.results import PlotSpec


def test_predictive_diagnostic_builders():
    specs = [
        PlotSpec("pr_curve", {"precision": [1.0, 0.8, 0.5], "recall": [0.0, 0.5, 1.0], "ap": 0.7}),
        PlotSpec("calibration", {"predicted": [0.1, 0.5, 0.9], "observed": [0.05, 0.4, 0.8], "brier": 0.1}),
        PlotSpec(
            "roc_ovr",
            {"curves": [
                {"label": "a", "fpr": [0.0, 1.0], "tpr": [0.0, 1.0], "auc": 0.5},
                {"label": "b", "fpr": [0.0, 1.0], "tpr": [0.0, 1.0], "auc": 0.6},
            ]},
        ),
        PlotSpec(
            "tree",
            {},
            data=pl.DataFrame(
                [
                    {"Id": 0, "Parent": None, "X": 1.0, "Y": 0.0, "Label": "x <= 0.5", "Leaf": 0, "Class": -1},
                    {"Id": 1, "Parent": 0, "X": 0.0, "Y": -1.0, "Label": "a", "Leaf": 1, "Class": 0},
                    {"Id": 2, "Parent": 0, "X": 2.0, "Y": -1.0, "Label": "b", "Leaf": 1, "Class": 1},
                ]
            ),
        ),
        PlotSpec(
            "learning_curve",
            {"score_label": "Accuracy"},
            data=pl.DataFrame(
                {
                    "Training Size": [10, 20],
                    "Train": [0.8, 0.9],
                    "Validation": [0.7, 0.8],
                    "Train Std": [0.01, 0.01],
                    "Validation Std": [0.02, 0.02],
                }
            ),
        ),
        PlotSpec(
            "partial_dependence",
            {"feature": "x"},
            data=pl.DataFrame({"Value": [1.0, 2.0], "Average": [0.3, 0.4]}),
        ),
        PlotSpec(
            "cv_scores",
            {"x": "Fold", "y": "Score"},
            data=pl.DataFrame({"Fold": ["Fold 1", "Fold 2"], "Score": [0.8, 0.9]}),
        ),
    ]
    for spec in specs:
        figure = build_figure(spec)
        assert figure.axes, spec.kind
