from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl

from statstudio.core import dtypes
from statstudio.core.formulas import evaluate_formula, formula_to_series
from statstudio.core.table import ROW_ID, ColumnSpec, DataTable, coerce_frame


class TransformError(ValueError):
    pass


def _declared_values(table: DataTable, column: str) -> pl.Series:
    """Return raw values with declared missing-value tokens applied."""
    return table._source_frame()[column]


def _numeric(series: pl.Series) -> np.ndarray:
    return series.cast(pl.Float64, strict=False).to_numpy()


def _row_ids(table: DataTable) -> list[int]:
    return [int(value) for value in table._df[ROW_ID].to_list()]


def filter_table(table: DataTable, expression: str, name: str | None = None) -> DataTable:
    source = table.analysis_df(include_excluded=True)
    mask = evaluate_formula(source, expression)
    if not isinstance(mask, pl.Series):
        raise TransformError("Filter expression must produce a boolean column.")
    frame = source.filter(mask.fill_null(False))
    result = DataTable(
        frame,
        name=name or f"{table.name} Filtered",
        source=f"Filter: {expression}",
        metadata=dict(table.metadata),
    )
    result.metadata["filter_source"] = table.name
    result.metadata["filter_expression"] = expression
    return result


def split_table(table: DataTable, column: str) -> list[DataTable]:
    if column not in table.data.columns:
        raise TransformError(f"Unknown column: {column}")
    frame = table.analysis_df(include_excluded=True).sort(column, nulls_last=True)
    results: list[DataTable] = []
    if frame.height == 0:
        return results
    for group in frame.partition_by(column, maintain_order=True, include_key=True):
        value = group[column][0]
        label = "Missing" if value is None else str(value)
        result = DataTable(
            group,
            name=f"{table.name} {column}={label}",
            source=f"Split {table.name} by {column}",
            metadata=dict(table.metadata),
        )
        results.append(result)
    return results


def stack_table(
    table: DataTable,
    id_columns: Sequence[str],
    value_columns: Sequence[str],
    variable_name: str = "Variable",
    value_name: str = "Value",
    name: str | None = None,
) -> DataTable:
    missing = [c for c in list(id_columns) + list(value_columns) if c not in table.data.columns]
    if missing:
        raise TransformError(f"Unknown columns: {', '.join(missing)}")
    result = table.analysis_df(include_excluded=True).unpivot(
        on=list(value_columns),
        index=list(id_columns),
        variable_name=variable_name,
        value_name=value_name,
    )
    return DataTable(result, name=name or f"{table.name} Stacked", source=f"Stack {table.name}")


def unstack_table(
    table: DataTable,
    index_columns: Sequence[str],
    column_column: str,
    value_column: str,
    aggregate: str = "mean",
    name: str | None = None,
) -> DataTable:
    missing = [c for c in list(index_columns) + [column_column, value_column] if c not in table.data.columns]
    if missing:
        raise TransformError(f"Unknown columns: {', '.join(missing)}")
    allowed = {"mean", "sum", "min", "max", "first", "last", "count", "median", "std", "var"}
    if aggregate not in allowed:
        raise TransformError(f"Unsupported aggregation: {aggregate}")
    frame = table.analysis_df(include_excluded=True)
    pivot = frame.pivot(
        on=column_column,
        index=list(index_columns),
        values=value_column,
        aggregate_function=aggregate,
        maintain_order=True,
    )
    pivot = pivot.rename({column: str(column) for column in pivot.columns})
    return DataTable(pivot, name=name or f"{table.name} Unstacked", source=f"Unstack {table.name}")


def transpose_table(table: DataTable, name: str | None = None) -> DataTable:
    frame = table.analysis_df(include_excluded=True)
    if frame.height == 0:
        raise TransformError("Cannot transpose an empty table.")
    columns = list(frame.columns)
    arrays = {column: frame[column].to_list() for column in columns}
    data: dict[str, Any] = {"Column": [str(column) for column in columns]}
    for row in range(frame.height):
        data[f"Row {row + 1}"] = [arrays[column][row] for column in columns]
    transposed = pl.DataFrame(data, strict=False)
    return DataTable(transposed, name=name or f"{table.name} Transposed", source=f"Transpose {table.name}")


def recode_column(
    table: DataTable,
    column: str,
    mapping: Mapping[Any, Any],
    default: Any = None,
    new_name: str | None = None,
    keep_unmapped: bool = True,
) -> DataTable:
    if column not in table.data.columns:
        raise TransformError(f"Unknown column: {column}")
    result = table.copy()
    source = _declared_values(result, column).to_list()

    def normalize(value: Any) -> Any:
        return _SENTINEL if value is None or dtypes.is_missing(value) else value

    normalized_mapping = {normalize(key): value for key, value in mapping.items()}
    values = []
    for value in source:
        key = normalize(value)
        if key in normalized_mapping:
            values.append(normalized_mapping[key])
        elif keep_unmapped:
            values.append(value)
        elif value is None or dtypes.is_missing(value):
            values.append(value)
        else:
            values.append(default)
    target = new_name or column
    series = pl.Series(target, values, strict=False)
    if target == column:
        result.replace_column(column, series)
    else:
        result.add_column(target, series)
    return result


class _Sentinel:
    pass


_SENTINEL = _Sentinel()


def replace_missing(
    table: DataTable,
    column: str,
    value: Any = 0,
    new_name: str | None = None,
) -> DataTable:
    if column not in table.data.columns:
        raise TransformError(f"Unknown column: {column}")
    result = table.copy()
    declared = _declared_values(result, column)
    values = declared.fill_null(value)
    if declared.dtype in (pl.Float32, pl.Float64):
        values = values.fill_nan(value)
    if new_name:
        result.add_column(new_name, values)
    else:
        result.replace_column(column, values)
    return result


def add_formula_column(
    table: DataTable,
    name: str,
    formula: str,
    description: str = "",
) -> None:
    if not name.strip():
        raise TransformError("Column name cannot be empty.")
    from statstudio.core.table import _infer_data_type, _infer_modeling_type

    series = formula_to_series(table._source_frame(), formula, name=name)
    spec = ColumnSpec(
        name=name,
        data_type=_infer_data_type(series.dtype),
        modeling_type=_infer_modeling_type(series.dtype),
        formula=formula,
        notes=description,
    )
    table.add_column(name, series, spec=spec, formula=formula)


def subset_columns(table: DataTable, columns: Sequence[str], name: str | None = None) -> DataTable:
    missing = [c for c in columns if c not in table.data.columns]
    if missing:
        raise TransformError(f"Unknown columns: {', '.join(missing)}")
    frame = table.analysis_df(include_excluded=True).select(list(columns))
    from statstudio.core.formulas import formula_references_column

    removed = set(table.specs) - set(columns)
    specs: dict[str, ColumnSpec] = {}
    for column in columns:
        spec = ColumnSpec.from_dict(table.specs[column].to_dict())
        if spec.formula and any(formula_references_column(spec.formula, missing) for missing in removed):
            spec.formula = None
        specs[column] = spec
    return DataTable(
        frame,
        name=name or f"{table.name} Subset",
        source=f"Columns from {table.name}",
        specs=specs,
        metadata=dict(table.metadata),
    )


def add_empty_column(
    table: DataTable,
    name: str,
    data_type: str = "numeric",
    default: Any = None,
) -> None:
    if name in table.data.columns:
        raise TransformError(f"Column {name!r} already exists.")
    height = table._df.height
    if data_type == "numeric":
        value = default if default not in {None, ""} else None
        if value is not None:
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise TransformError("Default value must be numeric.") from None
        series = pl.Series(name, [value] * height, dtype=pl.Float64)
        modeling = "continuous"
    elif data_type == "date":
        if default:
            try:
                parsed = pl.Series([default]).cast(pl.Utf8).str.to_datetime(strict=False)[0]
            except Exception:
                parsed = None
        else:
            parsed = None
        series = pl.Series(name, [parsed] * height, dtype=pl.Datetime)
        modeling = "continuous"
    else:
        series = pl.Series(name, ["" if default is None else str(default)] * height, dtype=pl.Utf8)
        modeling = "nominal"
    table.add_column(
        name,
        series,
        ColumnSpec(name=name, data_type=data_type, modeling_type=modeling),
    )


def standardize_columns(table: DataTable, columns: Sequence[str], suffix: str = "_z") -> None:
    for column in columns:
        if column not in table.data.columns:
            raise TransformError(f"Unknown column: {column}")
        values = _numeric(_declared_values(table, column))
        finite = values[np.isfinite(values)]
        if len(finite) < 2:
            continue
        mean = float(np.mean(finite))
        std = float(np.std(finite, ddof=1))
        if np.isfinite(std) and std > 0:
            standardized = (values - mean) / std
            table.add_column(
                f"{column}{suffix}",
                pl.Series(f"{column}{suffix}", standardized).fill_nan(None),
            )


def _next_row_ids(table: DataTable, count: int) -> list[int]:
    existing = _row_ids(table)
    start = (max(existing) + 1) if existing else 0
    return list(range(start, start + count))


def duplicate_rows(table: DataTable, row_ids: Sequence[Any]) -> int:
    ids = [int(row_id) for row_id in row_ids if int(row_id) in set(_row_ids(table))]
    if not ids:
        return 0
    copies = table._df.filter(pl.col(ROW_ID).is_in(ids))
    new_ids = _next_row_ids(table, copies.height)
    copies = copies.with_columns(pl.Series(ROW_ID, new_ids, dtype=pl.Int64))
    table._df = pl.concat([table._df, copies.select(table._df.columns)], how="vertical_relaxed")
    for source_id, target_id in zip(ids, new_ids):
        if source_id in table.excluded_rows:
            table.excluded_rows.add(target_id)
        if source_id in table.hidden_rows:
            table.hidden_rows.add(target_id)
        if source_id in table.row_labels:
            table.row_labels[target_id] = table.row_labels[source_id]
        if source_id in table.row_colors:
            table.row_colors[target_id] = table.row_colors[source_id]
        if source_id in table.row_markers:
            table.row_markers[target_id] = table.row_markers[source_id]
    table.recompute_formulas()
    table.modified = True
    return copies.height


def delete_rows(table: DataTable, row_ids: Sequence[Any]) -> int:
    ids = [int(row_id) for row_id in dict.fromkeys(row_ids) if int(row_id) in set(_row_ids(table))]
    if not ids:
        return 0
    table._df = table._df.filter(~pl.col(ROW_ID).is_in(ids))
    for row_id in ids:
        table.excluded_rows.discard(row_id)
        table.hidden_rows.discard(row_id)
        table.row_labels.pop(row_id, None)
        table.row_colors.pop(row_id, None)
        table.row_markers.pop(row_id, None)
    table.recompute_formulas()
    table.modified = True
    return len(ids)


def move_column(table: DataTable, column: str, offset: int) -> bool:
    columns = list(table.columns)
    if column not in columns:
        raise TransformError(f"Unknown column: {column}")
    index = columns.index(column)
    target = max(0, min(len(columns) - 1, index + offset))
    if target == index:
        return False
    columns.pop(index)
    columns.insert(target, column)
    table._df = table._df.select([ROW_ID] + columns)
    table.modified = True
    return True


def unhide_all_columns(table: DataTable) -> None:
    table.hidden_columns.clear()
    table.modified = True


def _render(value: Any) -> str:
    if isinstance(value, (float, np.floating)) and np.isfinite(value) and float(value).is_integer():
        return str(int(value))
    return str(value)


def find_replace(
    table: DataTable,
    columns: Sequence[str],
    find: str,
    replace: str,
    *,
    regex: bool = False,
    match_case: bool = True,
    whole_cell: bool = False,
) -> int:
    missing = [c for c in columns if c not in table.data.columns]
    if missing:
        raise TransformError(f"Unknown columns: {', '.join(missing)}")
    if find == "":
        raise TransformError("Search text cannot be empty.")
    formula_columns = {c for c in columns if table.specs.get(c) and table.specs[c].formula}
    columns = [c for c in columns if c not in formula_columns]
    pattern = find if regex else re.escape(find)
    if whole_cell:
        pattern = f"^(?:{pattern})\\Z"
    flags = 0 if match_case else re.IGNORECASE
    compiled = re.compile(pattern, flags)
    repl = replace if regex else (lambda match: replace)
    replacements = 0
    for column in columns:
        series = table._df[column]
        dtype = series.dtype
        was_numeric = dtypes.is_numeric(dtype) and not dtypes.is_boolean(dtype)
        was_integer = dtypes.is_integer(dtype)
        values = series.to_list()
        updated: list[Any] = []
        count = 0
        for value in values:
            if value is None or dtypes.is_missing(value):
                updated.append(value)
                continue
            text = _render(value)
            replaced = compiled.sub(repl, text)
            if replaced != text:
                count += 1
            updated.append(replaced)
        if not count:
            continue
        if was_numeric:
            parsed: list[Any] = []
            for value in updated:
                if value is None or dtypes.is_missing(value):
                    parsed.append(None)
                    continue
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    raise TransformError(
                        f"Replacement would make numeric column '{column}' non-numeric."
                    ) from None
                parsed.append(number)
            if was_integer and any(
                value is not None and not float(value).is_integer() for value in parsed
            ):
                raise TransformError(
                    f"Replacement would truncate integer column '{column}'."
                )
            if was_integer:
                parsed = [int(value) if value is not None else None for value in parsed]
            new_series = pl.Series(column, parsed, dtype=pl.Int64 if was_integer else pl.Float64)
        else:
            new_series = pl.Series(column, updated, strict=False)
        table._df = table._df.with_columns(new_series)
        replacements += count
    if replacements:
        table.recompute_formulas()
        table.modified = True
    return replacements


def boxcox_column(table: DataTable, column: str, new_name: str | None = None, shift: float | None = None) -> tuple[DataTable, float]:
    from scipy import stats

    if column not in table.data.columns:
        raise TransformError(f"Unknown column: {column}")
    values = _numeric(_declared_values(table, column))
    finite_mask = np.isfinite(values)
    clean = values[finite_mask]
    if len(clean) < 2:
        raise TransformError("Box-Cox requires at least two non-missing values.")
    minimum = float(clean.min())
    offset = shift if shift is not None else (abs(minimum) + 1.0 if minimum <= 0 else 0.0)
    shifted = clean + offset
    if (shifted <= 0).any():
        raise TransformError("Box-Cox requires strictly positive values; supply or increase the shift.")
    transformed, lam = stats.boxcox(shifted)
    result = table.copy()
    target = new_name or f"{column}_BoxCox"
    output = np.full(len(values), np.nan, dtype=float)
    output[finite_mask] = transformed
    result.add_column(
        target,
        pl.Series(target, output, dtype=pl.Float64),
        ColumnSpec(
            name=target,
            data_type="numeric",
            modeling_type="continuous",
            notes=f"Box-Cox lambda={lam:.6g}, shift={offset:.6g}",
        ),
    )
    return result, float(lam)


def rank_column(table: DataTable, column: str, new_name: str | None = None, method: str = "average") -> DataTable:
    if column not in table.data.columns:
        raise TransformError(f"Unknown column: {column}")
    result = table.copy()
    target = new_name or f"{column}_Rank"
    series = _declared_values(result, column).cast(pl.Float64, strict=False).rank(method=method)
    result.add_column(target, series.alias(target), ColumnSpec(name=target, data_type="numeric", modeling_type="continuous"))
    return result


def bin_column(
    table: DataTable,
    column: str,
    bins: int | Sequence[float] = 5,
    labels: Sequence[str] | None = None,
    new_name: str | None = None,
) -> DataTable:
    if column not in table.data.columns:
        raise TransformError(f"Unknown column: {column}")
    result = table.copy()
    target = new_name or f"{column}_Bin"
    values = _numeric(_declared_values(result, column))
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        raise TransformError("Column has no finite values to bin.")
    if isinstance(bins, int):
        if bins < 1:
            raise TransformError("Number of bins must be positive.")
        edges = np.linspace(float(finite.min()), float(finite.max()), bins + 1)
    else:
        edges = np.asarray(list(bins), dtype=float)
        if len(edges) < 2:
            raise TransformError("Provide at least two bin edges.")
    names = list(labels or [])
    if names and len(names) != len(edges) - 1:
        raise TransformError("Labels must match the number of bins.")
    if not names:
        names = [f"({edges[index]:.6g}, {edges[index + 1]:.6g}]" for index in range(len(edges) - 1)]
    index = np.digitize(values, edges[1:-1], right=True)
    binned = [
        None if not np.isfinite(value) else names[min(int(position), len(names) - 1)]
        for value, position in zip(values, index)
    ]
    result.add_column(
        target,
        pl.Series(target, binned, dtype=pl.Utf8),
        ColumnSpec(name=target, data_type="categorical", modeling_type="nominal"),
    )
    return result


def paste_frame(
    table: DataTable,
    frame: Any,
    start_row: int = 0,
    start_col: int = 0,
    use_names: bool = False,
) -> None:
    """Paste a rectangular clipboard frame into a table, mirroring grid paste."""
    incoming = coerce_frame(frame)
    if incoming.height == 0 and len(incoming.columns) == 0:
        return
    existing = list(table.columns)
    table.ensure_rows(start_row + incoming.height)
    row_count = table._df.height
    headers: list[str] = []
    used_names = set(existing)
    next_column = len(existing) + 1
    for offset in range(len(incoming.columns)):
        position = start_col + offset
        if use_names:
            name = str(incoming.columns[offset]).strip() or f"Column {position + 1}"
        elif position < len(existing):
            name = existing[position]
        else:
            while f"Column {next_column}" in used_names:
                next_column += 1
            name = f"Column {next_column}"
            next_column += 1
        used_names.add(name)
        headers.append(name)
    if use_names:
        outside = {name for position, name in enumerate(headers) if start_col + position >= len(existing)}
        for name in outside:
            if name in existing:
                raise TransformError(f"Column {name!r} already exists outside the paste range.")
        for position, name in enumerate(headers):
            target = start_col + position
            if target < len(existing) and existing[target] != name:
                table.rename_column(existing[target], name)
    row_ids = _row_ids(table)
    for offset, name in enumerate(headers):
        position = start_col + offset
        if position < len(table.columns):
            values = table._df[table.columns[position]].to_list()
        else:
            values = [None] * row_count
        for row in range(incoming.height):
            value = incoming.row(row)[offset]
            values[start_row + row] = None if value is None or dtypes.is_missing(value) else value
        series = pl.Series(name, values, strict=False)
        if position < len(table.columns) and not use_names:
            updates = []
            for row in range(incoming.height):
                value = incoming.row(row)[offset]
                updates.append((row_ids[start_row + row], name, "" if value is None else value))
            table.set_cells(updates)
            continue
        if position < len(table.columns):
            table.replace_column(table.columns[position], series)
        else:
            numeric = series.cast(pl.Float64, strict=False)
            if numeric.null_count() == series.null_count():
                series = numeric
            table.insert_column(name, series, position=position)
    table.recompute_formulas()
    table.modified = True


def text_to_columns(
    table: DataTable,
    column: str,
    separator: str = ",",
    new_names: Sequence[str] | None = None,
) -> DataTable:
    if column not in table.data.columns:
        raise TransformError(f"Unknown column: {column}")
    result = table.copy()
    values = _declared_values(result, column).to_list()
    split_values: list[list[Any]] = []
    width = 0
    for value in values:
        if value is None or dtypes.is_missing(value):
            split_values.append([])
            continue
        parts = str(value).split(separator)
        width = max(width, len(parts))
        split_values.append(parts)
    if width == 0:
        return result
    for parts in split_values:
        parts.extend([None] * (width - len(parts)))
    names = list(new_names or [f"{column}_{index + 1}" for index in range(width)])
    for index, name in enumerate(names[:width]):
        column_values = [parts[index] for parts in split_values]
        result.add_column(
            name,
            pl.Series(name, column_values, strict=False),
            ColumnSpec(name=name, data_type="text", modeling_type="nominal"),
        )
    return result
