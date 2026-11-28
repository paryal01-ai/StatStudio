from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from statstudio.core.formulas import evaluate_formula, formula_to_series
from statstudio.core.table import ColumnSpec, DataTable


class TransformError(ValueError):
    pass


def _declared_values(table: DataTable, column: str) -> pd.Series:
    """Return raw values with declared missing-value tokens applied."""
    return table._source_frame()[column]


def filter_table(table: DataTable, expression: str, name: str | None = None) -> DataTable:
    source = table.analysis_df(include_excluded=True)
    mask = evaluate_formula(source, expression)
    if not isinstance(mask, pd.Series):
        raise TransformError("Filter expression must produce a boolean column.")
    mask = mask.reindex(source.index, fill_value=False).fillna(False).astype(bool)
    frame = source.loc[mask].reset_index(drop=True)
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
    frame = table.analysis_df(include_excluded=True)
    results: list[DataTable] = []
    for value, group in frame.groupby(column, dropna=False, sort=True, observed=True):
        label = "Missing" if pd.isna(value) else str(value)
        result = DataTable(
            group.reset_index(drop=True),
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
    result = table.analysis_df(include_excluded=True).melt(
        id_vars=list(id_columns),
        value_vars=list(value_columns),
        var_name=variable_name,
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
    frame = table.analysis_df(include_excluded=True)
    pivot = frame.pivot_table(
        index=list(index_columns),
        columns=column_column,
        values=value_column,
        aggfunc=aggregate,
        dropna=False,
    )
    pivot.columns = [str(c) for c in pivot.columns]
    result = pivot.reset_index()
    return DataTable(result, name=name or f"{table.name} Unstacked", source=f"Unstack {table.name}")


def transpose_table(table: DataTable, name: str | None = None) -> DataTable:
    frame = table.analysis_df(include_excluded=True)
    if frame.empty:
        raise TransformError("Cannot transpose an empty table.")
    label_column = "Column"
    index = pd.Index([str(c) for c in frame.columns], name=label_column)
    transposed = pd.DataFrame(frame.to_numpy().T, index=index)
    transposed.columns = [f"Row {i + 1}" for i in range(transposed.shape[1])]
    result = transposed.reset_index()
    return DataTable(result, name=name or f"{table.name} Transposed", source=f"Transpose {table.name}")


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
    source = _declared_values(result, column)

    def is_missing(value: Any) -> bool:
        try:
            outcome = pd.isna(value)
        except (TypeError, ValueError):
            return False
        return bool(outcome) if np.isscalar(outcome) else False

    sentinel = object()

    def normalize(value: Any) -> Any:
        return sentinel if is_missing(value) else value

    normalized = source.map(normalize)
    normalized_mapping = {normalize(key): value for key, value in mapping.items()}
    values = normalized.map(normalized_mapping)
    mapped = normalized.isin(list(normalized_mapping.keys()))
    if keep_unmapped:
        values = values.where(mapped, source)
    else:
        missing_mask = source.map(is_missing).astype(bool)
        default_values = pd.Series(default, index=source.index, dtype=object)
        fallback = default_values.where(~missing_mask, source)
        values = values.where(mapped, fallback)
    target = new_name or column
    if target == column:
        result.replace_column(column, values)
    else:
        result.add_column(target, values)
    return result


def replace_missing(
    table: DataTable,
    column: str,
    value: Any = 0,
    new_name: str | None = None,
) -> DataTable:
    if column not in table.data.columns:
        raise TransformError(f"Unknown column: {column}")
    result = table.copy()
    values = _declared_values(result, column).fillna(value)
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
        data_type=_infer_data_type(series),
        modeling_type=_infer_modeling_type(series),
        formula=formula,
        notes=description,
    )
    table.add_column(name, series, spec=spec, formula=formula)


def subset_columns(table: DataTable, columns: Sequence[str], name: str | None = None) -> DataTable:
    missing = [c for c in columns if c not in table.data.columns]
    if missing:
        raise TransformError(f"Unknown columns: {', '.join(missing)}")
    frame = table.analysis_df(include_excluded=True).loc[:, list(columns)].reset_index(drop=True)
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
    if data_type == "numeric":
        value = default if default not in {None, ""} else np.nan
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise TransformError("Default value must be numeric.") from None
        series = pd.Series(value, index=table.data.index, dtype=float)
        modeling = "continuous"
    elif data_type == "date":
        series = pd.Series(pd.to_datetime(default) if default else pd.NaT, index=table.data.index, dtype="datetime64[ns]")
        modeling = "continuous"
    else:
        series = pd.Series("" if default is None else str(default), index=table.data.index, dtype=object)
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
        series = pd.to_numeric(_declared_values(table, column), errors="coerce")
        std = series.std(ddof=1)
        if std and not pd.isna(std):
            table.add_column(f"{column}{suffix}", (series - series.mean()) / std)


def _new_row_index(table: DataTable, count: int) -> pd.Index:
    existing = list(table.data.index)
    numeric: list[int] = []
    for value in existing:
        if isinstance(value, (int, np.integer)):
            numeric.append(int(value))
        elif isinstance(value, (float, np.floating)) and float(value).is_integer():
            numeric.append(int(value))
    start = (max(numeric) + 1) if numeric else len(existing)
    used = set(existing)
    while any(value in used for value in range(start, start + count)):
        start += 1
    return pd.RangeIndex(start, start + count)


def duplicate_rows(table: DataTable, row_ids: Sequence[Any]) -> int:
    row_ids = [row_id for row_id in row_ids if row_id in table.data.index]
    if not row_ids:
        return 0
    copies = table.data.loc[row_ids].copy()
    new_index = _new_row_index(table, len(copies))
    copies.index = new_index
    table._df = pd.concat([table.data, copies])
    for source_id, target_id in zip(row_ids, new_index):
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
    return len(copies)


def delete_rows(table: DataTable, row_ids: Sequence[Any]) -> int:
    ids = list(dict.fromkeys(row_id for row_id in row_ids if row_id in table.data.index))
    if not ids:
        return 0
    table._df = table.data.drop(index=ids)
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
    columns = list(table.data.columns)
    if column not in columns:
        raise TransformError(f"Unknown column: {column}")
    index = columns.index(column)
    target = max(0, min(len(columns) - 1, index + offset))
    if target == index:
        return False
    columns.pop(index)
    columns.insert(target, column)
    table._df = table.data.loc[:, columns]
    table.modified = True
    return True


def unhide_all_columns(table: DataTable) -> None:
    table.hidden_columns.clear()
    table.modified = True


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
    import re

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
    repl = replace if regex else (lambda m: replace)
    replacements = 0
    for column in columns:
        original = table.data[column]
        was_numeric = pd.api.types.is_numeric_dtype(original) and not pd.api.types.is_bool_dtype(original)

        def render(value):
            if pd.isna(value):
                return None
            if isinstance(value, (float, np.floating)) and np.isfinite(value) and float(value).is_integer():
                return str(int(value))
            return str(value)

        text = original.map(render)
        updated = text.map(lambda value: None if value is None else compiled.sub(repl, value))
        mask = text.notna() & updated.notna() & (updated != text)
        count = int(mask.sum())
        if not count:
            continue
        replacements += count
        if was_numeric:
            numeric = pd.to_numeric(updated, errors="coerce")
            if numeric[mask].isna().any():
                raise TransformError(
                    f"Replacement would make numeric column '{column}' non-numeric."
                )
            if original.dtype.kind in "iu":
                changed = numeric[mask].to_numpy(dtype=float)
                if not np.allclose(changed, np.round(changed)):
                    raise TransformError(
                        f"Replacement would truncate integer column '{column}'."
                    )
                numeric = numeric.astype(original.dtype)
            table._df[column] = numeric.where(text.notna(), original)
            continue
        replacement_values = original.astype(object).copy()
        replacement_values[mask] = updated[mask]
        table._df[column] = replacement_values.where(original.notna(), original)
    if replacements:
        table.recompute_formulas()
        table.modified = True
    return replacements


def boxcox_column(table: DataTable, column: str, new_name: str | None = None, shift: float | None = None) -> tuple[DataTable, float]:
    from scipy import stats

    if column not in table.data.columns:
        raise TransformError(f"Unknown column: {column}")
    values = pd.to_numeric(_declared_values(table, column), errors="coerce")
    clean = values.dropna()
    if len(clean) < 2:
        raise TransformError("Box-Cox requires at least two non-missing values.")
    minimum = float(clean.min())
    offset = shift if shift is not None else (abs(minimum) + 1.0 if minimum <= 0 else 0.0)
    shifted = clean + offset
    if (shifted <= 0).any():
        raise TransformError("Box-Cox requires strictly positive values; supply or increase the shift.")
    transformed, lam = stats.boxcox(shifted.to_numpy(dtype=float))
    result = table.copy()
    target = new_name or f"{column}_BoxCox"
    series = pd.Series(np.nan, index=result.data.index, dtype=float)
    series.loc[clean.index] = transformed
    result.add_column(target, series, ColumnSpec(name=target, data_type="numeric", modeling_type="continuous", notes=f"Box-Cox lambda={lam:.6g}, shift={offset:.6g}"))
    return result, float(lam)


def rank_column(table: DataTable, column: str, new_name: str | None = None, method: str = "average") -> DataTable:
    if column not in table.data.columns:
        raise TransformError(f"Unknown column: {column}")
    result = table.copy()
    target = new_name or f"{column}_Rank"
    result.add_column(target, pd.to_numeric(_declared_values(result, column), errors="coerce").rank(method=method), ColumnSpec(name=target, data_type="numeric", modeling_type="continuous"))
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
    binned = pd.cut(pd.to_numeric(_declared_values(result, column), errors="coerce"), bins=bins, labels=labels, include_lowest=True)
    result.add_column(target, binned.astype(object), ColumnSpec(name=target, data_type="categorical", modeling_type="nominal"))
    return result


def paste_frame(
    table: DataTable,
    frame: pd.DataFrame,
    start_row: int = 0,
    start_col: int = 0,
    use_names: bool = False,
) -> None:
    """Paste a rectangular clipboard frame into a table, mirroring grid paste."""
    if frame.empty and not len(frame.columns):
        return
    existing = list(table.columns)
    table.ensure_rows(start_row + len(frame))
    row_count = len(table.data)
    headers: list[str] = []
    used_names = set(existing)
    next_column = len(existing) + 1
    for offset in range(len(frame.columns)):
        position = start_col + offset
        if use_names:
            name = str(frame.columns[offset]).strip() or f"Column {position + 1}"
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
    for offset, name in enumerate(headers):
        position = start_col + offset
        values = [np.nan] * row_count
        if position < len(table.columns):
            values = list(table.data[table.columns[position]].tolist())
        for row in range(len(frame)):
            value = frame.iat[row, offset]
            values[start_row + row] = None if pd.isna(value) else value
        series = pd.Series(values, index=table.data.index)
        if position >= len(table.columns):
            numeric = pd.to_numeric(series, errors="coerce")
            if numeric.notna().sum() == series.notna().sum():
                series = numeric
        elif pd.api.types.is_numeric_dtype(table.data[table.columns[position]].dtype):
            series = pd.to_numeric(series, errors="coerce")
        if use_names or position >= len(table.columns):
            if position < len(table.columns):
                table.replace_column(table.columns[position], series)
            else:
                table.insert_column(name, series, position=position)
        else:
            updates = []
            for row in range(len(frame)):
                value = frame.iat[row, offset]
                updates.append((table.data.index[start_row + row], name, "" if pd.isna(value) else value))
            table.set_cells(updates)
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
    values = _declared_values(result, column)
    valid = values.notna()
    split = values.where(valid, "").astype(str).str.split(separator, expand=True, regex=False)
    split = split.where(valid, None)
    width = split.shape[1]
    names = list(new_names or [f"{column}_{index + 1}" for index in range(width)])
    for index, name in enumerate(names[:width]):
        result.add_column(name, split.iloc[:, index], ColumnSpec(name=name, data_type="text", modeling_type="nominal"))
    return result
