from __future__ import annotations

import ast
import datetime as _dt
import keyword
import math
import operator
import re
from typing import Any, Callable, Iterable

import numpy as np
import polars as pl


class FormulaError(ValueError):
    pass


# ---------------------------------------------------------------------------
# Series/scalar helpers (polars Series + numpy arrays)
# ---------------------------------------------------------------------------
def _is_series(value: Any) -> bool:
    return isinstance(value, pl.Series)


def _is_array(value: Any) -> bool:
    return isinstance(value, np.ndarray) and value.ndim == 1


def _length(values: Iterable[Any]) -> int | None:
    for value in values:
        if _is_series(value):
            return len(value)
        if _is_array(value):
            return value.shape[0]
    return None


def _numeric_array(value: Any, length: int) -> np.ndarray:
    if _is_series(value):
        return value.cast(pl.Float64, strict=False).to_numpy()
    if _is_array(value):
        if value.dtype == object:
            return np.asarray([_as_float(item) for item in value], dtype=float)
        return value.astype(float)
    return np.full(length, _as_float(value), dtype=float)


def _object_array(value: Any, length: int) -> np.ndarray:
    if _is_series(value):
        return np.asarray(value.to_list(), dtype=object)
    if _is_array(value):
        return value.astype(object)
    return np.full(length, value, dtype=object)


def _has_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (float, np.floating)):
        return bool(math.isnan(float(value)))
    return False


def _as_float(value: Any) -> float:
    if _has_missing(value):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _series(values: Any, name: str = "") -> pl.Series:
    if isinstance(values, pl.Series):
        return values
    return pl.Series(name, list(values))


def _scalar_or_series(result: np.ndarray, length: int | None) -> Any:
    if length is None:
        return result
    return pl.Series("", result.tolist())


def _replace_nonfinite(values: np.ndarray) -> np.ndarray:
    if values.dtype == bool or values.dtype == object:
        return values
    array = np.asarray(values, dtype=float)
    array[~np.isfinite(array)] = np.nan
    return array


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------
def _logical_and(left: Any, right: Any) -> Any:
    length = _length([left, right])
    if length is None:
        if _has_missing(left) or _has_missing(right):
            return np.nan
        return bool(left) and bool(right)
    la = _object_array(left, length)
    ra = _object_array(right, length)
    return pl.Series(
        "",
        [None if (_has_missing(a) or _has_missing(b)) else (bool(a) and bool(b)) for a, b in zip(la, ra)],
    )


def _logical_or(left: Any, right: Any) -> Any:
    length = _length([left, right])
    if length is None:
        if _has_missing(left) or _has_missing(right):
            return np.nan
        return bool(left) or bool(right)
    la = _object_array(left, length)
    ra = _object_array(right, length)
    return pl.Series(
        "",
        [None if (_has_missing(a) or _has_missing(b)) else (bool(a) or bool(b)) for a, b in zip(la, ra)],
    )


def _logical_not(value: Any) -> Any:
    if _is_series(value):
        items = value.to_list()
        return pl.Series("", [None if _has_missing(item) else (not bool(item)) for item in items])
    if _has_missing(value):
        return np.nan
    return not bool(value)


def _safe_binop(function: Callable[[Any, Any], Any], left: Any, right: Any) -> Any:
    length = _length([left, right])
    if length is None:
        try:
            with np.errstate(divide="ignore", invalid="ignore"):
                result = function(left, right)
        except ZeroDivisionError:
            return np.nan
        except (TypeError, ValueError) as exc:
            raise FormulaError(f"Invalid arithmetic: {exc}") from exc
        if isinstance(result, (float, np.floating)) and not np.isfinite(result):
            return np.nan
        return result
    try:
        la = _numeric_array(left, length)
        ra = _numeric_array(right, length)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = function(la, ra)
    except (TypeError, ValueError) as exc:
        raise FormulaError(f"Invalid arithmetic: {exc}") from exc
    return pl.Series("", _replace_nonfinite(np.asarray(result, dtype=float)).tolist())


def _membership_values(value: Any) -> list[Any]:
    if isinstance(value, str):
        return [value]
    if _is_series(value):
        return value.to_list()
    if isinstance(value, (np.ndarray, list, tuple, set, frozenset, dict)):
        return list(value)
    try:
        return list(value)
    except TypeError:
        return [value]


def _where(condition: Any, when_true: Any, when_false: Any) -> Any:
    if _is_series(condition) or _is_array(condition):
        length = _length([condition, when_true, when_false])
        if length is None:
            length = len(condition)
        truth = (
            np.asarray(condition.to_list(), dtype=object)
            if _is_series(condition)
            else np.asarray(condition, dtype=object)
        )
        true_values = _object_array(when_true, length)
        false_values = _object_array(when_false, length)
        result = [t if bool(c) else f for c, t, f in zip(truth, true_values, false_values)]
        return pl.Series("", result, strict=False)
    if _has_missing(condition):
        return np.nan
    return when_true if bool(condition) else when_false


def _if_missing(value: Any, replacement: Any) -> Any:
    if _is_series(value):
        result = value.fill_null(replacement)
        if value.dtype in (pl.Float32, pl.Float64):
            result = result.fill_nan(replacement)
        return result
    return replacement if _has_missing(value) else value


def _safe_round(value: Any, decimals: int = 0) -> Any:
    if _is_series(value):
        return pl.Series("", np.round(value.cast(pl.Float64, strict=False).to_numpy(), int(decimals)).tolist())
    return np.round(value, int(decimals))


def _zscore(value: Any) -> Any:
    if _is_series(value):
        array = value.cast(pl.Float64, strict=False).to_numpy()
        std = np.nanstd(array, ddof=1) if np.count_nonzero(np.isfinite(array)) > 1 else np.nan
        if not np.isfinite(std) or std == 0:
            return pl.Series("", [np.nan] * len(array))
        return pl.Series("", ((array - np.nanmean(array)) / std).tolist())
    return 0.0


def _normalize(value: Any) -> Any:
    if _is_series(value):
        array = value.cast(pl.Float64, strict=False).to_numpy()
        low, high = np.nanmin(array), np.nanmax(array)
        if high == low:
            return pl.Series("", [np.nan] * len(array))
        return pl.Series("", ((array - low) / (high - low)).tolist())
    return 0.0


def _rank(value: Any) -> Any:
    if _is_series(value):
        return value.cast(pl.Float64, strict=False).rank(method="average")
    return 1.0


def _agg(function: Callable[[np.ndarray], Any], value: Any) -> Any:
    if _is_series(value):
        return function(value.cast(pl.Float64, strict=False).to_numpy())
    return function(np.asarray([value], dtype=float))


def _concat(*values: Any) -> Any:
    length = _length(values)
    if length is None:
        if any(_has_missing(value) for value in values):
            return np.nan
        return "".join(str(value) for value in values)
    columns = [_object_array(value, length) for value in values]
    result = []
    for row in zip(*columns):
        if any(_has_missing(item) for item in row):
            result.append(None)
        else:
            result.append("".join("" if item is None else str(item) for item in row))
    return pl.Series("", result)


def _string_map(value: Any, function: Callable[[str], Any]) -> Any:
    if _is_series(value):
        return pl.Series("", [None if _has_missing(item) else function(str(item)) for item in value.to_list()])
    return np.nan if _has_missing(value) else function(str(value))


def _contains(value: Any, pattern: str, case: bool = True, regex: bool = False) -> Any:
    needle = str(pattern)

    def check(text: str) -> bool:
        if regex:
            return re.search(needle, text, 0 if case else re.IGNORECASE) is not None
        return needle in text if case else needle.lower() in text.lower()

    if _is_series(value):
        return pl.Series("", [False if _has_missing(item) else check(str(item)) for item in value.to_list()])
    if _has_missing(value):
        return False
    return check(str(value))


def _starts_with(value: Any, prefix: str, case: bool = True) -> Any:
    def check(text: str) -> bool:
        return text.startswith(prefix) if case else text.lower().startswith(prefix.lower())

    if _is_series(value):
        return pl.Series("", [False if _has_missing(item) else check(str(item)) for item in value.to_list()])
    if _has_missing(value):
        return False
    return check(str(value))


def _ends_with(value: Any, suffix: str, case: bool = True) -> Any:
    def check(text: str) -> bool:
        return text.endswith(suffix) if case else text.lower().endswith(suffix.lower())

    if _is_series(value):
        return pl.Series("", [False if _has_missing(item) else check(str(item)) for item in value.to_list()])
    if _has_missing(value):
        return False
    return check(str(value))


def _lower(value: Any) -> Any:
    return _string_map(value, str.lower)


def _upper(value: Any) -> Any:
    return _string_map(value, str.upper)


def _strip(value: Any) -> Any:
    return _string_map(value, str.strip)


def _replace(value: Any, old: str, new: str) -> Any:
    return _string_map(value, lambda text: text.replace(str(old), str(new)))


def _missing_mask(value: pl.Series) -> pl.Series:
    if value.dtype in (pl.Float32, pl.Float64):
        return value.is_null() | value.is_nan()
    return value.is_null()


def _parse_datetime(value: Any) -> Any:
    if _is_series(value):
        if value.dtype in (pl.Date, pl.Datetime):
            return value
        return value.cast(pl.Utf8).str.to_datetime(strict=False)
    if _has_missing(value):
        return None
    if isinstance(value, (pl.Date, pl.Datetime)):
        return value
    try:
        return _dt.datetime.fromisoformat(str(value))
    except ValueError:
        return None


def _date_part(value: Any, part: str) -> Any:
    if _is_series(value):
        parsed = _parse_datetime(value)
        if parsed is None:
            return pl.Series("", [None] * len(value))
        if part == "year":
            return parsed.dt.year()
        if part == "month":
            return parsed.dt.month()
        return parsed.dt.day()
    parsed = _parse_datetime(value)
    return getattr(parsed, part) if parsed is not None else np.nan


def _functions() -> dict[str, Callable[..., Any]]:
    return {
        "col": lambda name: None,
        "Q": lambda name: None,
        "where": _where,
        "ifelse": _where,
        "if_missing": _if_missing,
        "is_missing": lambda value: _missing_mask(value) if _is_series(value) else _has_missing(value),
        "isnull": lambda value: _missing_mask(value) if _is_series(value) else _has_missing(value),
        "isna": lambda value: _missing_mask(value) if _is_series(value) else _has_missing(value),
        "notnull": lambda value: ~_missing_mask(value) if _is_series(value) else (not _has_missing(value)),
        "notmissing": lambda value: ~_missing_mask(value) if _is_series(value) else (not _has_missing(value)),
        "abs": lambda value: value.abs() if _is_series(value) else (np.nan if _has_missing(value) else abs(value)),
        "sqrt": lambda value: _unary(value, np.sqrt),
        "log": lambda value: _unary(value, np.log),
        "ln": lambda value: _unary(value, np.log),
        "log10": lambda value: _unary(value, np.log10),
        "log2": lambda value: _unary(value, np.log2),
        "exp": lambda value: _unary(value, np.exp),
        "sin": lambda value: _unary(value, np.sin),
        "cos": lambda value: _unary(value, np.cos),
        "tan": lambda value: _unary(value, np.tan),
        "floor": lambda value: _unary(value, np.floor),
        "ceil": lambda value: _unary(value, np.ceil),
        "pow": lambda left, right: _safe_binop(np.power, left, right),
        "round": _safe_round,
        "minimum": lambda left, right: _safe_binop(np.minimum, left, right),
        "maximum": lambda left, right: _safe_binop(np.maximum, left, right),
        "min": lambda left, right: _safe_binop(np.minimum, left, right),
        "max": lambda left, right: _safe_binop(np.maximum, left, right),
        "mean": lambda value: _agg(np.nanmean, value),
        "median": lambda value: _agg(np.nanmedian, value),
        "std": lambda value: _agg(lambda a: np.nanstd(a, ddof=1), value),
        "var": lambda value: _agg(lambda a: np.nanvar(a, ddof=1), value),
        "sum": lambda value: _agg(np.nansum, value),
        "count": lambda value: (int(value.drop_nulls().len())) if _is_series(value) else int(not _has_missing(value)),
        "quantile": lambda value, q: _agg(lambda a: np.nanquantile(a, float(q)), value),
        "zscore": _zscore,
        "normalize": _normalize,
        "rank": _rank,
        "concat": _concat,
        "lower": _lower,
        "upper": _upper,
        "strip": _strip,
        "contains": _contains,
        "startswith": _starts_with,
        "endswith": _ends_with,
        "replace": _replace,
        "year": lambda value: _date_part(value, "year"),
        "month": lambda value: _date_part(value, "month"),
        "day": lambda value: _date_part(value, "day"),
        "today": lambda: _dt.datetime.now(),
        "row": lambda: None,
    }


def _unary(value: Any, function: Callable[[np.ndarray], np.ndarray]) -> Any:
    if _is_series(value):
        array = value.cast(pl.Float64, strict=False).to_numpy()
        with np.errstate(invalid="ignore"):
            result = function(array)
        return pl.Series("", _replace_nonfinite(np.asarray(result, dtype=float)).tolist())
    try:
        result = function(_as_float(value))
    except (TypeError, ValueError) as exc:
        raise FormulaError(f"Invalid arithmetic: {exc}") from exc
    return np.nan if not np.isfinite(result) else result


_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_CMPOPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}

_ALLOWED_KEYWORDS = {
    "contains": {"case", "regex"},
    "startswith": {"case"},
    "endswith": {"case"},
    "round": {"decimals"},
}


class _Evaluator:
    def __init__(self, df: pl.DataFrame) -> None:
        self.df = df
        self.functions = _functions()
        self.functions["col"] = self._column
        self.functions["Q"] = self._column
        self.functions["row"] = lambda: pl.Series("", np.arange(1, self.df.height + 1).tolist())

    def _column(self, name: str) -> pl.Series:
        if name not in self.df.columns:
            raise FormulaError(f"Unknown column: {name!r}")
        return self.df[name]

    def evaluate(self, expression: str) -> Any:
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            raise FormulaError(f"Invalid formula: {exc.msg}") from exc
        return self.visit(tree.body)

    def visit(self, node: ast.AST) -> Any:
        method = getattr(self, f"visit_{type(node).__name__}", None)
        if method is None:
            raise FormulaError(f"Unsupported syntax: {type(node).__name__}")
        return method(node)

    def visit_Constant(self, node: ast.Constant) -> Any:
        return node.value

    def visit_Name(self, node: ast.Name) -> Any:
        if node.id in {"True", "False", "None"}:
            return {"True": True, "False": False, "None": None}[node.id]
        if node.id in self.df.columns:
            return self.df[node.id]
        if node.id in self.functions:
            return self.functions[node.id]
        raise FormulaError(
            f"Unknown name {node.id!r}. Use col(\"name\") for columns that are not valid identifiers."
        )

    def visit_BinOp(self, node: ast.BinOp) -> Any:
        operation = _BINOPS.get(type(node.op))
        if operation is None:
            raise FormulaError("Unsupported operator.")
        return _safe_binop(operation, self.visit(node.left), self.visit(node.right))

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        value = self.visit(node.operand)
        if isinstance(node.op, ast.USub):
            if _is_series(value):
                return -value.cast(pl.Float64, strict=False)
            return -value
        if isinstance(node.op, ast.UAdd):
            return value
        if isinstance(node.op, ast.Not):
            return _logical_not(value)
        raise FormulaError("Unsupported unary operator.")

    def visit_BoolOp(self, node: ast.BoolOp) -> Any:
        result = self.visit(node.values[0])
        for operand in node.values[1:]:
            if isinstance(node.op, ast.And) and result is False:
                return False
            if isinstance(node.op, ast.Or) and result is True:
                return True
            value = self.visit(operand)
            if isinstance(node.op, ast.And):
                result = _logical_and(result, value)
            elif isinstance(node.op, ast.Or):
                result = _logical_or(result, value)
            else:
                raise FormulaError("Unsupported boolean operator.")
        return result

    def visit_Compare(self, node: ast.Compare) -> Any:
        left = self.visit(node.left)
        result: Any = True
        for op_node, comparator_node in zip(node.ops, node.comparators):
            right = self.visit(comparator_node)
            if isinstance(op_node, ast.In):
                result = _membership(left, right, negate=False)
            elif isinstance(op_node, ast.NotIn):
                result = _membership(left, right, negate=True)
            elif isinstance(op_node, (ast.Is, ast.IsNot)):
                if _is_series(left):
                    piece = _missing_mask(left)
                elif _is_series(right):
                    piece = _missing_mask(right)
                else:
                    piece = _has_missing(left) if right is None else (left is right)
                if isinstance(op_node, ast.IsNot):
                    piece = _logical_not(piece) if not _is_series(piece) else ~piece
                result = _logical_and(result, piece)
            else:
                operation = _CMPOPS.get(type(op_node))
                if operation is None:
                    raise FormulaError("Unsupported comparison.")
                result = _logical_and(result, _compare(operation, left, right))
            left = right
        return result

    def visit_IfExp(self, node: ast.IfExp) -> Any:
        return _where(self.visit(node.test), self.visit(node.body), self.visit(node.orelse))

    def visit_Call(self, node: ast.Call) -> Any:
        if not isinstance(node.func, ast.Name):
            raise FormulaError("Only named functions are allowed.")
        function = self.functions.get(node.func.id)
        if function is None:
            raise FormulaError(f"Unknown function: {node.func.id!r}")
        allowed = _ALLOWED_KEYWORDS.get(node.func.id, set())
        keywords: dict[str, Any] = {}
        for keyword_node in node.keywords:
            if keyword_node.arg is None or keyword_node.arg not in allowed:
                name = keyword_node.arg or "**"
                raise FormulaError(f"Keyword argument {name!r} is not supported for {node.func.id}.")
            keywords[keyword_node.arg] = self.visit(keyword_node.value)
        args = [self.visit(argument) for argument in node.args]
        try:
            return function(*args, **keywords)
        except FormulaError:
            raise
        except Exception as exc:
            raise FormulaError(f"Error calling {node.func.id}: {exc}") from exc

    def visit_Attribute(self, node: ast.Attribute) -> Any:
        raise FormulaError("Attribute access is not allowed in formulas.")

    def visit_Subscript(self, node: ast.Subscript) -> Any:
        raise FormulaError("Subscript access is not allowed in formulas.")

    def visit_List(self, node: ast.List) -> Any:
        return [self.visit(element) for element in node.elts]

    def visit_Tuple(self, node: ast.Tuple) -> Any:
        return tuple(self.visit(element) for element in node.elts)

    def visit_Set(self, node: ast.Set) -> Any:
        return {self.visit(element) for element in node.elts}

    def visit_Dict(self, node: ast.Dict) -> Any:
        return {
            self.visit(key): self.visit(value)
            for key, value in zip(node.keys, node.values)
            if key is not None
        }


def _membership(left: Any, right: Any, *, negate: bool) -> Any:
    values = _membership_values(right)
    if _is_series(left):
        items = left.to_list()
        result = [item in values for item in items]
        if negate:
            result = [not item for item in result]
        return pl.Series("", result)
    if _is_series(right):
        items = right.to_list()
        result = [left in [item] for item in items]
        if negate:
            result = [not item for item in result]
        return pl.Series("", result)
    result = left in values
    return (not result) if negate else result


def _compare(operation: Callable[[Any, Any], Any], left: Any, right: Any) -> Any:
    length = _length([left, right])
    if length is None:
        try:
            return operation(left, right)
        except TypeError:
            if _has_missing(left) or _has_missing(right):
                return False
            raise FormulaError("Invalid comparison.")
    la = _object_array(left, length)
    ra = _object_array(right, length)
    result = []
    for a, b in zip(la, ra):
        try:
            result.append(bool(operation(a, b)))
        except TypeError:
            result.append(False)
    return pl.Series("", result)


def evaluate_formula(df: pl.DataFrame, expression: str) -> Any:
    if not expression or not expression.strip():
        raise FormulaError("Formula is empty.")
    return _Evaluator(df).evaluate(expression)


def formula_to_series(df: pl.DataFrame, expression: str, name: str | None = None) -> pl.Series:
    result = evaluate_formula(df, expression)
    if _is_series(result):
        series = result
    else:
        series = pl.Series("", [result] * df.height)
    if name:
        series = series.alias(name)
    return series


def rename_column_in_formula(expression: str, old: str, new: str) -> str:
    """Rewrite references to a renamed column in a formula, preserving other text."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return expression

    class _Renamer(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id == old:
                if new.isidentifier() and not keyword.iskeyword(new):
                    return ast.copy_location(ast.Name(id=new, ctx=node.ctx), node)
                return ast.copy_location(
                    ast.Call(
                        func=ast.Name(id="col", ctx=ast.Load()),
                        args=[ast.Constant(value=new)],
                        keywords=[],
                    ),
                    node,
                )
            return node

        def visit_Call(self, node: ast.Call) -> ast.AST:
            node.args = [self.visit(argument) for argument in node.args]
            node.keywords = [self.visit(keyword_) for keyword_ in node.keywords]
            if isinstance(node.func, ast.Name) and node.func.id in {"col", "Q"} and node.args:
                argument = node.args[0]
                if isinstance(argument, ast.Constant) and argument.value == old:
                    node.args[0] = ast.copy_location(ast.Constant(value=new), argument)
            elif not isinstance(node.func, ast.Name):
                node.func = self.visit(node.func)
            return node

    try:
        renamed = _Renamer().visit(tree)
        ast.fix_missing_locations(renamed)
        return ast.unparse(renamed.body)
    except Exception:
        return expression


def formula_references_column(expression: str, column: str) -> bool:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return column in expression
    call_functions = {
        id(node.func)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == column and id(node) not in call_functions:
            return True
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"col", "Q"}
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == column
        ):
            return True
    return False


def validate_formula(df: pl.DataFrame, expression: str) -> tuple[bool, str]:
    try:
        result = evaluate_formula(df, expression)
        if _is_series(result):
            missing = int(_missing_mask(result).sum())
            return True, f"Valid: {len(result)} rows, {missing} missing"
        return True, f"Valid: scalar value {result!r}"
    except Exception as exc:
        return False, str(exc)


def formula_dependencies(expression: str, columns: Iterable[str]) -> set[str]:
    names = {str(column) for column in columns}
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return {name for name in names if name in expression}
    call_functions = {
        id(node.func)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    dependencies: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in names and id(node) not in call_functions:
            dependencies.add(node.id)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"col", "Q"}
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and str(node.args[0].value) in names
        ):
            dependencies.add(str(node.args[0].value))
    return dependencies


def formula_evaluation_order(specs: dict[str, Any]) -> list[str]:
    formula_columns = {name for name, spec in specs.items() if getattr(spec, "formula", None)}
    dependencies = {
        name: formula_dependencies(specs[name].formula, formula_columns) & formula_columns
        for name in formula_columns
    }
    ordered: list[str] = []
    remaining = dict(dependencies)
    while remaining:
        ready = sorted(name for name, deps in remaining.items() if not (deps - set(ordered)))
        if not ready:
            break
        for name in ready:
            ordered.append(name)
            remaining.pop(name, None)
    return ordered


def find_formula_cycles(specs: dict[str, Any]) -> list[list[str]]:
    formula_columns = {name for name, spec in specs.items() if getattr(spec, "formula", None)}
    dependencies = {
        name: formula_dependencies(specs[name].formula, formula_columns) & formula_columns
        for name in formula_columns
    }
    index = 0
    indices: dict[str, int] = {}
    lowlinks: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[list[str]] = []

    def visit(node: str) -> None:
        nonlocal index
        indices[node] = index
        lowlinks[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)
        for dependency in sorted(dependencies.get(node, set())):
            if dependency not in indices:
                visit(dependency)
                lowlinks[node] = min(lowlinks[node], lowlinks[dependency])
            elif dependency in on_stack:
                lowlinks[node] = min(lowlinks[node], indices[dependency])
        if lowlinks[node] == indices[node]:
            component: list[str] = []
            while True:
                member = stack.pop()
                on_stack.discard(member)
                component.append(member)
                if member == node:
                    break
            if len(component) > 1 or (len(component) == 1 and node in dependencies.get(node, set())):
                cycles.append(sorted(component))

    for node in sorted(formula_columns):
        if node not in indices:
            visit(node)
    return cycles
