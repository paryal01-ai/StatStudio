from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from statstudio.stats import encoding, predictive


def test_detect_role_and_encoding_suggestions():
    assert encoding.detect_role(pd.Series([0, 1, 0, 1])) == encoding.BINARY
    assert encoding.detect_role(pd.Series([0.5, 1.5, 2.5])) == encoding.CONTINUOUS
    assert encoding.detect_role(pd.Series(list("abcabc"))) == encoding.NOMINAL
    ordered = pd.Series(pd.Categorical(["low", "high", "mid"], categories=["low", "mid", "high"], ordered=True))
    assert encoding.detect_role(ordered) == encoding.ORDINAL

    assert encoding.suggest_encoding(encoding.NOMINAL, 3) == encoding.DROP_FIRST
    assert encoding.suggest_encoding(encoding.NOMINAL, 25) == encoding.FREQUENCY
    assert encoding.suggest_encoding(encoding.CONTINUOUS, 100, "neural") == encoding.PASSTHROUGH
    assert encoding.suggest_encoding(encoding.CONTINUOUS, 100, "cart") == encoding.PASSTHROUGH


def test_resolve_specs_honors_overrides_and_model_family():
    size = 12
    frame = pd.DataFrame(
        {
            "x": np.linspace(0.1, 1.2, size),
            "cat": ["b", "a", "b", "c"] * 3,
            "many": [f"level-{index}" for index in range(size)],
        }
    )
    specs = {spec.column: spec for spec in encoding.resolve_specs(frame, list(frame.columns), None, model_family="neural")}
    assert specs["x"].role == encoding.CONTINUOUS
    assert specs["x"].encoding == encoding.PASSTHROUGH
    assert specs["cat"].encoding == encoding.DROP_FIRST
    assert specs["many"].encoding == encoding.FREQUENCY

    overrides = [{"column": "cat", "role": encoding.ORDINAL, "encoding": encoding.ORDINAL, "order": ["a", "b", "c"]}]
    resolved = {spec.column: spec for spec in encoding.resolve_specs(frame, ["x", "cat", "many"], overrides, model_family="cart")}
    assert resolved["cat"].role == encoding.ORDINAL
    assert resolved["cat"].encoding == encoding.ORDINAL
    assert resolved["cat"].order == ["a", "b", "c"]


def test_encoders_fit_on_training_rows_only():
    frame = pd.DataFrame({"cat": ["a", "b", "a", "a", "b", "c"], "y": [1.0, 2.0, 1.5, 1.8, 2.2, 9.0]})
    spec = encoding.EncodingSpec("cat", encoding.NOMINAL, encoding.FREQUENCY)
    encoders = encoding.fit_encoders(frame, [spec], np.array([0, 1, 2, 3]), frame["y"].to_numpy())
    encoder = encoders["cat"]
    assert encoder.counts == {"a": 0.75, "b": 0.25}

    transformed = encoder.transform(pd.Series(["a", "b", "c", None]))
    assert transformed["cat"].tolist() == pytest.approx([0.75, 0.25, 0.0, 0.0])


def test_target_encoding_uses_prior_for_unseen_levels():
    frame = pd.DataFrame({"cat": ["a", "a", "b"], "y": [1.0, 3.0, 5.0]})
    spec = encoding.EncodingSpec("cat", encoding.NOMINAL, encoding.TARGET)
    encoders = encoding.fit_encoders(frame, [spec], np.array([0, 1, 2]), frame["y"].to_numpy())
    encoder = encoders["cat"]
    prior = 3.0
    assert encoder.prior == pytest.approx(prior)
    transformed = encoder.transform(pd.Series(["unseen", None]))
    assert transformed["cat"].tolist() == pytest.approx([prior, prior])


def test_target_encoding_is_out_of_fold_for_training_rows():
    frame = pd.DataFrame(
        {
            "cat": ["a", "a", "b", "b", "b", "a"],
            "y": [0.0, 2.0, 10.0, 10.0, 10.0, 999.0],
        }
    )
    spec = encoding.EncodingSpec("cat", encoding.NOMINAL, encoding.TARGET)
    train_idx = np.arange(5)
    encoders = encoding.fit_encoders(frame, [spec], train_idx, frame["y"].to_numpy())
    encoder = encoders["cat"]
    is_train = np.zeros(len(frame), dtype=bool)
    is_train[train_idx] = True
    transformed = encoder.transform(frame["cat"], y=frame["y"].to_numpy(), oof_mask=is_train)
    values = transformed["cat"].to_numpy()
    assert values[0] == pytest.approx(6.0)
    assert values[1] == pytest.approx(64 / 11)
    assert values[2] == pytest.approx(7.0)
    assert values[5] == pytest.approx(5.5)


def test_predictive_groups_encoded_importance_by_original_variable():
    rng = np.random.default_rng(3)
    n = 80
    frame = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "cat": rng.choice(["a", "b", "c"], size=n),
            "y": rng.normal(size=n),
        }
    )
    result = predictive.cart(frame, "y", ["x", "cat"], validation=20)
    importance = next(table.frame for table in result.tables if table.title == "Variable Importance")
    assert set(importance["Variable"]) == {"x", "cat"}
    detail = next(table.frame for table in result.tables if table.title == "Variable Importance Detail")
    assert set(detail["Variable"]) == {"x", "cat"}
    assert set(detail[detail["Variable"] == "cat"]["Encoded column"]) == {"cat_b", "cat_c"}

    session = result.prediction_session
    assert session.grouping["cat"] == ["cat_b", "cat_c"]
    assert list(session.encoders) == ["x", "cat"]
    assert [spec.column for spec in session.specs] == ["x", "cat"]
    assert result.params["encodings"][1]["encoding"] == encoding.DROP_FIRST

def test_multiclass_target_encoding_uses_numeric_codes():
    frame = pd.DataFrame({"cat": ["a", "a", "b", "b", "c", "c"], "y": ["u", "u", "v", "v", "w", "w"]})
    spec = encoding.EncodingSpec("cat", encoding.NOMINAL, encoding.TARGET)
    codes = np.array([0, 0, 1, 1, 2, 2], dtype=float)
    encoders = encoding.fit_encoders(
        frame,
        [spec],
        np.arange(len(frame)),
        codes,
        classification=True,
        class_labels=["u", "v", "w"],
    )
    encoder = encoders["cat"]
    assert encoder.feature_names() == ["cat_te_u", "cat_te_v", "cat_te_w"]
    transformed = encoder.transform(pd.Series(["a", "b", "c"]))
    assert transformed.loc[0, "cat_te_u"] > transformed.loc[0, "cat_te_v"]
    assert transformed.loc[1, "cat_te_v"] > transformed.loc[1, "cat_te_u"]
    assert transformed.loc[2, "cat_te_w"] > transformed.loc[2, "cat_te_u"]


def test_continuous_role_rejects_text_columns():
    frame = pd.DataFrame({"text": ["a", "b", "c"]})
    with pytest.raises(ValueError, match="not numeric"):
        encoding.resolve_specs(frame, ["text"], [{"column": "text", "role": encoding.CONTINUOUS, "encoding": encoding.PASSTHROUGH}])


def test_resolve_specs_accepts_simple_encoding_mapping():
    frame = pd.DataFrame({"cat": ["a", "b", "a", "b"]})
    spec = encoding.resolve_specs(frame, ["cat"], {"cat": encoding.ONEHOT})[0]
    assert spec.role == encoding.BINARY
    assert spec.encoding == encoding.ONEHOT

