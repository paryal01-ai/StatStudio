from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

CONTINUOUS = "continuous"
NOMINAL = "nominal"
ORDINAL = "ordinal"
BINARY = "binary"

ROLES = (CONTINUOUS, NOMINAL, ORDINAL, BINARY)

PASSTHROUGH = "passthrough"
STANDARDIZE = "standardize"
ONEHOT = "onehot"
DROP_FIRST = "drop_first"
ORDINAL_CODE = "ordinal"
BINARY_CODE = "binary"
FREQUENCY = "frequency"
TARGET = "target"

ENCODING_LABELS: dict[str, str] = {
    PASSTHROUGH: "None (numeric)",
    STANDARDIZE: "Standardize",
    ONEHOT: "One-hot (all levels)",
    DROP_FIRST: "One-hot (drop first)",
    ORDINAL_CODE: "Ordinal (integer codes)",
    BINARY_CODE: "Binary (0/1)",
    FREQUENCY: "Frequency",
    TARGET: "Target (smoothed)",
}

ROLE_LABELS: dict[str, str] = {
    CONTINUOUS: "Continuous",
    NOMINAL: "Nominal (categorical)",
    ORDINAL: "Ordinal (ordered)",
    BINARY: "Binary",
}

ROLE_ENCODINGS: dict[str, tuple[str, ...]] = {
    CONTINUOUS: (PASSTHROUGH, STANDARDIZE, ORDINAL_CODE),
    BINARY: (BINARY_CODE, ONEHOT, DROP_FIRST, FREQUENCY, TARGET, ORDINAL_CODE),
    NOMINAL: (DROP_FIRST, ONEHOT, FREQUENCY, TARGET, ORDINAL_CODE),
    ORDINAL: (ORDINAL_CODE, ONEHOT, DROP_FIRST),
}

HIGH_CARDINALITY_CUTOFF = 10
TARGET_SMOOTHING = 10.0
# SVM and neural models scale internally in a Pipeline, so continuous predictors
# default to passthrough rather than being standardized twice.
STANDARDIZE_FAMILIES: set[str] = set()


def _label(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (bool, np.bool_)):
        return "True" if bool(value) else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if number.is_integer():
            return str(int(number))
        return repr(number)
    return str(value)


def _numeric_key(value: str) -> tuple[int, float, str]:
    try:
        return (0, float(value), value)
    except (TypeError, ValueError):
        return (1, 0.0, value)


def _sorted_levels(labels: pd.Series, order: Sequence[Any] | None = None) -> list[str]:
    present = {label for label in labels.dropna().tolist() if label is not None}
    if order:
        ordered = [str(value) for value in order if str(value) in present]
        remaining = sorted(present - set(ordered), key=_numeric_key)
        return ordered + remaining
    return sorted(present, key=_numeric_key)


def data_type(series: pd.Series) -> str:
    """Human-readable storage type for the encoding review dialog."""
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return "boolean"
    if pd.api.types.is_numeric_dtype(dtype):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    if isinstance(dtype, pd.CategoricalDtype):
        return "categorical"
    return "text"


def detect_role(
    series: pd.Series,
    declared_modeling_type: str | None = None,
    *,
    n_distinct: int | None = None,
) -> str:
    declared = str(declared_modeling_type or "").strip().lower()
    if declared in {"ordinal"}:
        return ORDINAL
    if declared in {"nominal", "categorical"}:
        return NOMINAL
    if declared in {"continuous", "numeric"} and pd.api.types.is_numeric_dtype(series.dtype):
        return CONTINUOUS
    distinct = int(series.nunique(dropna=True) if n_distinct is None else n_distinct)
    if isinstance(series.dtype, pd.CategoricalDtype):
        return ORDINAL if series.dtype.ordered else NOMINAL
    if pd.api.types.is_bool_dtype(series.dtype):
        return BINARY
    if pd.api.types.is_numeric_dtype(series.dtype):
        return BINARY if distinct == 2 else CONTINUOUS
    if distinct == 2:
        return BINARY
    return NOMINAL


def suggest_encoding(
    role: str,
    n_distinct: int,
    model_family: str = "",
    *,
    cutoff: int = HIGH_CARDINALITY_CUTOFF,
) -> str:
    if role == CONTINUOUS:
        return STANDARDIZE if str(model_family).lower() in STANDARDIZE_FAMILIES else PASSTHROUGH
    if role == BINARY:
        return BINARY_CODE
    if role == ORDINAL:
        return ORDINAL_CODE
    if int(n_distinct) <= int(cutoff):
        return DROP_FIRST
    return FREQUENCY


@dataclass
class EncodingSpec:
    column: str
    role: str
    encoding: str
    order: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "role": self.role,
            "encoding": self.encoding,
            "order": list(self.order),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EncodingSpec":
        return cls(
            column=str(payload.get("column", "")),
            role=str(payload.get("role", NOMINAL)),
            encoding=str(payload.get("encoding", DROP_FIRST)),
            order=[str(value) for value in payload.get("order") or []],
        )


def resolve_specs(
    frame: pd.DataFrame,
    columns: Sequence[str],
    encodings: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
    *,
    model_family: str = "",
    cutoff: int = HIGH_CARDINALITY_CUTOFF,
) -> list[EncodingSpec]:
    provided: dict[str, Mapping[str, Any]] = {}
    if isinstance(encodings, Mapping):
        for key, value in encodings.items():
            if isinstance(value, Mapping):
                provided[str(key)] = value
            elif isinstance(value, str):
                provided[str(key)] = {"encoding": value}
    elif encodings:
        for item in encodings:
            if isinstance(item, Mapping) and item.get("column"):
                provided[str(item["column"])] = item

    specs: list[EncodingSpec] = []
    for column in columns:
        if column not in frame.columns:
            continue
        series = frame[column]
        n_distinct = int(series.nunique(dropna=True))
        choice = provided.get(column, {})
        role = str(choice.get("role") or "").strip().lower()
        if role not in ROLES:
            declared = (frame.attrs.get("modeling_types") or {}).get(column)
            role = detect_role(series, declared, n_distinct=n_distinct)
        elif role == CONTINUOUS and not pd.api.types.is_numeric_dtype(series.dtype):
            raise ValueError(
                f"Predictor '{column}' is not numeric; choose a categorical role instead of Continuous."
            )
        encoding = str(choice.get("encoding") or "").strip().lower()
        if encoding not in ROLE_ENCODINGS.get(role, ()):
            encoding = suggest_encoding(role, n_distinct, model_family, cutoff=cutoff)
        order = [str(value) for value in (choice.get("order") or [])]
        if not order and role == ORDINAL:
            labels = series.map(_label)
            if isinstance(series.dtype, pd.CategoricalDtype) and series.dtype.ordered:
                order = _sorted_levels(labels, [str(value) for value in series.cat.categories])
            else:
                order = _sorted_levels(labels)
        specs.append(EncodingSpec(column=column, role=role, encoding=encoding, order=order))
    return specs


def _smoothed_target(
    labels: pd.Series,
    targets: pd.Series,
    prior: float,
    smoothing: float,
) -> dict[str, float]:
    mapping: dict[str, float] = {}
    valid = labels.notna() & targets.notna()
    grouped = targets[valid].groupby(labels[valid])
    for level, values in grouped:
        count = float(values.count())
        mean = float(values.mean())
        mapping[str(level)] = (count * mean + smoothing * prior) / (count + smoothing)
    return mapping


def _target_stats(
    labels: pd.Series,
    targets: pd.Series,
) -> tuple[dict[str, float], dict[str, float]]:
    valid = labels.notna() & targets.notna()
    grouped = targets[valid].groupby(labels[valid])
    sums: dict[str, float] = {}
    counts: dict[str, float] = {}
    for level, values in grouped:
        sums[str(level)] = float(values.sum())
        counts[str(level)] = float(values.count())
    return sums, counts


def _leave_one_out_encoding(
    labels: pd.Series,
    full: pd.Series,
    targets: np.ndarray,
    oof_mask: np.ndarray,
    sums: Mapping[str, float],
    counts: Mapping[str, float],
    prior: float,
    smoothing: float,
) -> np.ndarray:
    target_series = pd.Series(np.asarray(targets, dtype=float), index=labels.index)
    level_counts = labels.map(lambda value: counts.get(value, 0.0) if value is not None else 0.0)
    level_sums = labels.map(lambda value: sums.get(value, 0.0) if value is not None else 0.0)
    loo_count = level_counts - 1.0
    denominator = loo_count + smoothing
    numerator = (level_sums - target_series) + smoothing * prior
    oof = numerator / denominator
    oof = oof.where(labels.notna() & (loo_count > 0.0), full)
    values = full.to_numpy(dtype=float).copy()
    mask = np.asarray(oof_mask, dtype=bool)
    values[mask] = oof.to_numpy(dtype=float)[mask]
    return values


class ColumnEncoder:
    """Fit/persist a single column's encoding on training data only."""

    def __init__(self, spec: EncodingSpec, *, smoothing: float = TARGET_SMOOTHING) -> None:
        self.spec = spec
        self.smoothing = float(smoothing)
        self.levels: list[str] = []
        self.mapping: dict[str, float] = {}
        self.counts: dict[str, float] = {}
        self.mean = 0.0
        self.std = 1.0
        self.prior = 0.0
        self.target_columns: list[str] = []
        self.class_labels: list[str] = []
        self._target_sums: dict[str, float] = {}
        self._target_counts: dict[str, float] = {}
        self._class_maps: dict[str, dict[str, float]] = {}
        self._class_sums: dict[str, dict[str, float]] = {}
        self._class_counts: dict[str, dict[str, float]] = {}
        self._class_priors: dict[str, float] = {}

    @property
    def column(self) -> str:
        return self.spec.column

    @property
    def encoding(self) -> str:
        return self.spec.encoding

    def fit(
        self,
        series: pd.Series,
        y: np.ndarray | None = None,
        *,
        classification: bool = False,
        class_labels: Sequence[str] | None = None,
    ) -> "ColumnEncoder":
        encoding = self.spec.encoding
        if encoding in {PASSTHROUGH, STANDARDIZE}:
            numeric = pd.to_numeric(series, errors="coerce")
            finite = numeric[np.isfinite(numeric)]
            self.mean = float(finite.mean()) if len(finite) else 0.0
            std = float(finite.std(ddof=0)) if len(finite) else 0.0
            self.std = std if std > 0 and np.isfinite(std) else 1.0
            return self

        labels = series.map(_label)
        self.levels = _sorted_levels(labels, self.spec.order)
        if encoding == ORDINAL_CODE:
            self.mapping = {level: float(index) for index, level in enumerate(self.levels)}
        elif encoding == BINARY_CODE:
            if self.levels:
                self.mapping = {self.levels[0]: 0.0}
                if len(self.levels) > 1:
                    self.mapping[self.levels[-1]] = 1.0
        elif encoding == FREQUENCY:
            total = max(1, int(labels.notna().sum()))
            counts = labels.value_counts()
            self.counts = {str(level): float(count) / total for level, count in counts.items()}
        elif encoding == TARGET:
            self._fit_target(labels, y, classification, class_labels)
        return self

    def _fit_target(
        self,
        labels: pd.Series,
        y: np.ndarray | None,
        classification: bool,
        class_labels: Sequence[str] | None,
    ) -> None:
        if y is None or len(y) == 0:
            self.spec = EncodingSpec(self.column, self.spec.role, FREQUENCY, self.spec.order)
            total = max(1, int(labels.notna().sum()))
            self.counts = {str(level): float(count) / total for level, count in labels.value_counts().items()}
            return
        target = pd.Series(np.asarray(y, dtype=float))
        target.index = labels.index
        if classification:
            codes = sorted(pd.unique(target.dropna()).tolist())
            self.class_labels = (
                [str(value) for value in codes] if class_labels is None else [str(value) for value in class_labels]
            )
            if len(codes) <= 2:
                self.prior = float(target.mean()) if target.notna().any() else 0.0
                self.mapping = _smoothed_target(labels, target, self.prior, self.smoothing)
                self._target_sums, self._target_counts = _target_stats(labels, target)
                self.target_columns = [self.column]
            else:
                self.target_columns = [f"{self.column}_te_{label}" for label in self.class_labels]
                self.mapping = {}
                self._class_maps = {}
                self._class_sums = {}
                self._class_counts = {}
                self._class_priors = {}
                for code in codes:
                    index = int(code)
                    label = self.class_labels[index] if 0 <= index < len(self.class_labels) else str(code)
                    binary = (target == float(code)).astype(float)
                    prior = float(binary.mean()) if binary.notna().any() else 0.0
                    self._class_priors[label] = prior
                    self._class_sums[label], self._class_counts[label] = _target_stats(labels, binary)
                    self._class_maps[label] = _smoothed_target(labels, binary, prior, self.smoothing)
        else:
            self.prior = float(target.mean()) if target.notna().any() else 0.0
            self.mapping = _smoothed_target(labels, target, self.prior, self.smoothing)
            self._target_sums, self._target_counts = _target_stats(labels, target)
            self.target_columns = [self.column]

    def transform(self, series: pd.Series, y: np.ndarray | None = None, oof_mask: np.ndarray | None = None) -> pd.DataFrame:
        encoding = self.spec.encoding
        index = series.index
        if encoding == PASSTHROUGH:
            return pd.DataFrame({self.column: pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)}, index=index)
        if encoding == STANDARDIZE:
            values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
            return pd.DataFrame({self.column: (values - self.mean) / self.std}, index=index)

        labels = series.map(_label)
        if encoding == ORDINAL_CODE:
            values = labels.map(lambda value: self.mapping.get(value, -1.0) if value is not None else -1.0)
            return pd.DataFrame({self.column: values.to_numpy(dtype=float)}, index=index)
        if encoding == BINARY_CODE:
            values = labels.map(lambda value: self.mapping.get(value, 0.0) if value is not None else 0.0)
            return pd.DataFrame({self.column: values.to_numpy(dtype=float)}, index=index)
        if encoding == FREQUENCY:
            values = labels.map(lambda value: self.counts.get(value, 0.0) if value is not None else 0.0)
            return pd.DataFrame({self.column: values.to_numpy(dtype=float)}, index=index)
        if encoding == TARGET:
            if len(self.target_columns) > 1:
                data = {}
                y_array = np.asarray(y, dtype=float) if y is not None else None
                for position, label in enumerate(self.class_labels):
                    mapping = self._class_maps.get(label, {})
                    prior = self._class_priors.get(label, 0.0)
                    full = labels.map(lambda value, m=mapping: m.get(value, prior) if value is not None else prior)
                    if oof_mask is not None and y_array is not None and len(y_array) == len(labels):
                        own = (y_array == position).astype(float)
                        values = _leave_one_out_encoding(
                            labels,
                            full,
                            own,
                            oof_mask,
                            self._class_sums.get(label, {}),
                            self._class_counts.get(label, {}),
                            prior,
                            self.smoothing,
                        )
                    else:
                        values = full.to_numpy(dtype=float)
                    data[f"{self.column}_te_{label}"] = values
                return pd.DataFrame(data, index=index)
            full = labels.map(lambda value: self.mapping.get(value, self.prior) if value is not None else self.prior)
            if oof_mask is not None and y is not None and len(y) == len(labels):
                values = _leave_one_out_encoding(
                    labels,
                    full,
                    np.asarray(y, dtype=float),
                    oof_mask,
                    self._target_sums,
                    self._target_counts,
                    self.prior,
                    self.smoothing,
                )
            else:
                values = full.to_numpy(dtype=float)
            return pd.DataFrame({self.column: values}, index=index)

        levels = self.levels
        if encoding == DROP_FIRST:
            levels = self.levels[1:]
        data = {}
        for level in levels:
            data[f"{self.column}_{level}"] = (labels == level).to_numpy(dtype=float)
        if not data:
            data[self.column] = np.zeros(len(series), dtype=float)
        return pd.DataFrame(data, index=index)

    def feature_names(self) -> list[str]:
        encoding = self.spec.encoding
        if encoding in {PASSTHROUGH, STANDARDIZE, ORDINAL_CODE, BINARY_CODE, FREQUENCY}:
            return [self.column]
        if encoding == TARGET and len(self.target_columns) > 1:
            return list(self.target_columns)
        if encoding == TARGET:
            return [self.column]
        levels = self.levels[1:] if encoding == DROP_FIRST else self.levels
        return [f"{self.column}_{level}" for level in levels] or [self.column]


def fit_encoders(
    frame: pd.DataFrame,
    specs: Sequence[EncodingSpec],
    fit_indices: np.ndarray,
    y: np.ndarray | None,
    *,
    classification: bool = False,
    class_labels: Sequence[str] | None = None,
) -> dict[str, ColumnEncoder]:
    indices = np.asarray(fit_indices, dtype=int)
    encoders: dict[str, ColumnEncoder] = {}
    for spec in specs:
        if spec.column not in frame.columns:
            continue
        series = frame[spec.column].iloc[indices] if len(indices) else frame[spec.column]
        target = None
        if y is not None and len(indices):
            target = np.asarray(y, dtype=float)[indices]
        encoder = ColumnEncoder(spec)
        encoder.fit(series, target, classification=classification, class_labels=class_labels)
        encoders[spec.column] = encoder
    return encoders


def transform_frame(
    frame: pd.DataFrame,
    specs: Sequence[EncodingSpec],
    encoders: Mapping[str, ColumnEncoder],
    y: np.ndarray | None = None,
    oof_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str], dict[str, list[str]]]:
    pieces: list[np.ndarray] = []
    names: list[str] = []
    grouping: dict[str, list[str]] = {}
    for spec in specs:
        if spec.column not in frame.columns:
            continue
        encoder = encoders.get(spec.column)
        if encoder is None:
            continue
        encoded = encoder.transform(frame[spec.column], y=y, oof_mask=oof_mask)
        columns = list(encoded.columns)
        pieces.append(encoded.to_numpy(dtype=float))
        names.extend(columns)
        grouping[spec.column] = columns
    if not pieces:
        return np.empty((len(frame), 0)), [], {}
    return np.hstack(pieces), names, grouping


def encode_frame(
    frame: pd.DataFrame,
    specs: Sequence[EncodingSpec],
    fit_indices: np.ndarray,
    y: np.ndarray | None = None,
    *,
    classification: bool = False,
    class_labels: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str], dict[str, list[str]], dict[str, ColumnEncoder]]:
    encoders = fit_encoders(
        frame,
        specs,
        fit_indices,
        y,
        classification=classification,
        class_labels=class_labels,
    )
    matrix, names, grouping = transform_frame(frame, specs, encoders)
    return matrix, names, grouping, encoders
