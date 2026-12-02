"""Test-only DataFrame/Series conveniences.

The application is polars-only. Some tests were originally written against a
pandas-like API (``.loc``, ``.iloc``, ``.at``, ``.set_index`` ...). This module
adds equivalent read/write helpers to polars objects for the test suite only; it
is imported from ``conftest.py`` and never used by application code.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import polars as pl

_ORIG_FRAME_TO_NUMPY = pl.DataFrame.to_numpy
_ORIG_SERIES_TO_NUMPY = pl.Series.to_numpy
_ORIG_FRAME_GETITEM = pl.DataFrame.__getitem__
_ORIG_SERIES_GETITEM = pl.Series.__getitem__
_ORIG_SERIES_CONTAINS = pl.Series.__contains__
_ORIG_FRAME_INIT = pl.DataFrame.__init__


def _is_scalar_key(key: Any) -> bool:
    if callable(key):
        return False
    return not isinstance(key, (pl.Series, slice, list, tuple, np.ndarray)) and key is not None


def _positional(frame: pl.DataFrame, row: int) -> int:
    return row if row >= 0 else frame.height + row


def _mask_positions(mask: pl.Series) -> list[int]:
    return [index for index, flag in enumerate(mask.fill_null(False).to_list()) if flag]


def _row_positions(frame: pl.DataFrame, key: Any, index_col: str | None) -> list[int]:
    if callable(key) and not isinstance(key, type):
        key = key(frame)
    if isinstance(key, pl.Series):
        return _mask_positions(key)
    if isinstance(key, np.ndarray):
        return [index for index, flag in enumerate(key.tolist()) if flag]
    if isinstance(key, list):
        if index_col is None:
            return [int(value) for value in key]
        wanted = set(key)
        return [index for index, value in enumerate(frame[index_col].to_list()) if value in wanted]
    if isinstance(key, slice):
        if index_col is None:
            start = 0 if key.start is None else _positional(frame, int(key.start))
            stop = frame.height if key.stop is None else _positional(frame, int(key.stop)) + 1
            return list(range(start, stop, key.step or 1))
        labels = frame[index_col].to_list()
        start = 0 if key.start is None else labels.index(key.start)
        stop = len(labels) if key.stop is None else labels.index(key.stop) + 1
        return list(range(start, stop))
    if isinstance(key, (int, np.integer)) and index_col is None:
        ids = getattr(frame, "_statstudio_row_ids", None)
        if ids is not None and int(key) in ids:
            return [ids.index(int(key))]
        return [_positional(frame, int(key))]
    if index_col is not None:
        return [index for index, value in enumerate(frame[index_col].to_list()) if value == key]
    return [int(key)]


class _LocIndexer:
    def __init__(self, frame: pl.DataFrame) -> None:
        self.frame = frame

    @property
    def _index_col(self) -> str | None:
        return getattr(self.frame, "_compat_index", None)

    def _select(self, key: Any) -> pl.DataFrame:
        positions = _row_positions(self.frame, key, self._index_col)
        result = self.frame[positions]
        ids = getattr(self.frame, "_statstudio_row_ids", None)
        if ids is not None:
            result._statstudio_row_ids = [ids[position] for position in positions]
        return result

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, tuple) and len(key) == 2:
            row_key, col_key = key
            if _is_scalar_key(row_key):
                frame = self._select(row_key)
                return frame[col_key][0] if frame.height else None
            return self._select(row_key)[col_key]
        if _is_scalar_key(key):
            frame = self._select(key)
            return frame.row(0, named=True) if frame.height else None
        return self._select(key)

    def __setitem__(self, key: Any, value: Any) -> None:
        if isinstance(key, tuple) and len(key) == 2:
            row_key, col_key = key
        else:
            row_key, col_key = key, None
        if col_key is None:
            raise TypeError("loc assignment requires a column")
        positions = _row_positions(self.frame, row_key, self._index_col)
        values = self.frame[col_key].to_list()
        for position in positions:
            values[position] = value
        self.frame._df = self.frame.with_columns(pl.Series(col_key, values))._df


class _ILocIndexer:
    def __init__(self, frame: pl.DataFrame) -> None:
        self.frame = frame

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, tuple) and len(key) == 2:
            rows, cols = key
            if isinstance(rows, slice):
                frame = self.frame[rows]
                return frame[self.frame.columns[cols]] if isinstance(cols, int) else frame
            row = _positional(self.frame, int(rows))
            return self.frame.row(row)[cols]
        if isinstance(key, slice):
            start = 0 if key.start is None else int(key.start)
            stop = self.frame.height if key.stop is None else int(key.stop)
            if start < 0:
                start += self.frame.height
            if stop < 0:
                stop += self.frame.height
            return self.frame[start:stop:key.step]
        row = _positional(self.frame, int(key))
        return self.frame.row(row, named=True)


class _AtIndexer:
    def __init__(self, frame: pl.DataFrame) -> None:
        self.frame = frame

    def __getitem__(self, key: Any) -> Any:
        row, column = key
        positions = _row_positions(self.frame, row, getattr(self.frame, "_compat_index", None))
        return self.frame[column][positions[0]]

    def __setitem__(self, key: Any, value: Any) -> None:
        row, column = key
        positions = _row_positions(self.frame, row, getattr(self.frame, "_compat_index", None))
        values = self.frame[column].to_list()
        for position in positions:
            values[position] = value
        self.frame._df = self.frame.with_columns(pl.Series(column, values))._df


class _SeriesILoc:
    def __init__(self, series: pl.Series) -> None:
        self.series = series

    def __getitem__(self, key: Any) -> Any:
        return self.series[key]


def _clone(self: pl.DataFrame) -> pl.DataFrame:
    return self.clone()


def _assign(self: pl.DataFrame, **kwargs: Any) -> pl.DataFrame:
    exprs = []
    for name, value in kwargs.items():
        if isinstance(value, pl.Series):
            exprs.append(value.alias(name))
        elif isinstance(value, (list, tuple, np.ndarray)):
            exprs.append(pl.Series(name, value))
        elif np.isscalar(value) or value is None:
            exprs.append(pl.lit(value).alias(name))
        else:
            exprs.append(value.alias(name))
    return self.with_columns(exprs)


def _set_index(self: pl.DataFrame, column: str, *args: Any, **kwargs: Any) -> pl.DataFrame:
    frame = self.clone()
    frame._compat_index = column
    return frame


def _setitem(self: pl.DataFrame, key: Any, value: Any) -> None:
    if isinstance(value, pl.Series):
        series = value.alias(key)
    elif isinstance(value, (list, tuple, np.ndarray)):
        series = pl.Series(key, value)
    elif np.isscalar(value) or value is None:
        series = pl.lit(value).alias(key)
    else:
        series = value.alias(key)
    self._df = self.with_columns(series)._df


def _astype(self: pl.Series, dtype: Any) -> pl.Series:
    mapping = {
        int: pl.Int64,
        float: pl.Float64,
        str: pl.Utf8,
        bool: pl.Boolean,
        "int": pl.Int64,
        "int64": pl.Int64,
        "float": pl.Float64,
        "float64": pl.Float64,
        "str": pl.Utf8,
        "string": pl.Utf8,
    }
    return self.cast(mapping.get(dtype, dtype))


def _frame_to_dict(self: pl.DataFrame, orient: str = "dict", *args: Any, **kwargs: Any) -> Any:
    if orient in {"records", "row"}:
        return self.to_dicts()
    return {column: self[column].to_list() for column in self.columns}


def _frame_to_numpy(self: pl.DataFrame, dtype: Any = None, *args: Any, **kwargs: Any) -> np.ndarray:
    result = _ORIG_FRAME_TO_NUMPY(self)
    return result.astype(dtype) if dtype is not None else result


def _series_to_numpy(self: pl.Series, dtype: Any = None, *args: Any, **kwargs: Any) -> np.ndarray:
    result = _ORIG_SERIES_TO_NUMPY(self)
    return result.astype(dtype) if dtype is not None else result


def _frame_to_csv(self: pl.DataFrame, *args: Any, **kwargs: Any) -> Any:
    path = kwargs.pop("path_or_buf", None)
    if path is None and args:
        path = args[0]
    if path is None:
        buffer = io.StringIO()
        self.write_csv(buffer)
        return buffer.getvalue()
    return self.write_csv(path)



def _frame_index(self: pl.DataFrame) -> list[int]:
    ids = getattr(self, "_statstudio_row_ids", None)
    return list(ids) if ids is not None else list(range(self.height))


def _frame_getitem(self: pl.DataFrame, key: Any) -> Any:
    result = _ORIG_FRAME_GETITEM(self, key)
    index_col = getattr(self, "_compat_index", None)
    if index_col is not None and isinstance(result, pl.Series) and key != index_col:
        result._compat_index_values = _ORIG_FRAME_GETITEM(self, index_col).to_list()
    return result


def _series_getitem(self: pl.Series, key: Any) -> Any:
    labels = getattr(self, "_compat_index_values", None)
    if labels is not None and isinstance(key, str):
        try:
            return _ORIG_SERIES_GETITEM(self, labels.index(key))
        except ValueError:
            pass
    return _ORIG_SERIES_GETITEM(self, key)


def _series_isna(self: pl.Series) -> pl.Series:
    result = self.is_null()
    if self.dtype.is_float():
        result = result | self.is_nan().fill_null(False)
    return result


def _series_contains(self: pl.Series, key: Any) -> bool:
    labels = getattr(self, "_compat_index_values", None)
    if labels is not None:
        return key in labels
    return _ORIG_SERIES_CONTAINS(self, key)


def _frame_init(self: pl.DataFrame, data: Any = None, *args: Any, index: Any = None, **kwargs: Any) -> None:
    _ORIG_FRAME_INIT(self, data, *args, **kwargs)
    if index is not None:
        self._statstudio_row_ids = list(index)


def install() -> None:
    pl.DataFrame.__init__ = _frame_init
    pl.DataFrame.loc = property(_LocIndexer)
    pl.DataFrame.__getitem__ = _frame_getitem
    pl.DataFrame.iloc = property(_ILocIndexer)
    pl.DataFrame.at = property(_AtIndexer)
    pl.DataFrame.index = property(_frame_index)
    pl.DataFrame.empty = property(lambda self: self.height == 0)
    pl.DataFrame.copy = _clone
    pl.DataFrame.assign = _assign
    pl.DataFrame.set_index = _set_index
    pl.DataFrame.__setitem__ = _setitem
    pl.DataFrame.to_numpy = _frame_to_numpy
    pl.DataFrame.to_csv = _frame_to_csv
    pl.DataFrame.dropna = lambda self, *args, **kwargs: self.drop_nulls()

    pl.Series.iloc = property(_SeriesILoc)
    pl.Series.__getitem__ = _series_getitem
    pl.Series.__contains__ = _series_contains
    pl.Series.dropna = lambda self, *args, **kwargs: self.drop_nulls()
    pl.Series.astype = _astype
    pl.Series.isna = _series_isna
    pl.Series.notna = lambda self: self.is_not_null()
    pl.Series.tolist = lambda self: self.to_list()
    pl.Series.nunique = lambda self: self.n_unique()
    pl.Series.to_numpy = _series_to_numpy
