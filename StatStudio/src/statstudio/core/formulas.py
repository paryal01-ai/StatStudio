from __future__ import annotations

import ast
import keyword
import operator
import re
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd


class FormulaError(ValueError):
    pass


def _series_or_scalar(value: Any, index: pd.Index) -> Any:
    if isinstance(value, pd.Series):
        return value
    if isinstance(value, np.ndarray):
        if value.ndim == 1 and len(value) == len(index):
            return pd.Series(value, index=index)
        return value
    if isinstance(value, pd.Index):
        return pd.Series(value, index=index)
    return value


def _is_series(value: Any) -> bool:
    return isinstance(value, pd.Series)


def _logical_and(left: Any, right: Any) -> Any:
    if _is_series(left) or _is_series(right):
        return left & right
    return bool(left) and bool(right)


def _logical_or(left: Any, right: Any) -> Any:
    if _is_series(left) or _is_series(right):
        return left | right
    return bool(left) or bool(right)


def _logical_not(value: Any) -> Any:
    if _is_series(value):
        if pd.api.types.is_bool_dtype(value.dtype) or pd.api.types.is_numeric_dtype(value.dtype):
            return value.map(lambda item: np.nan if pd.isna(item) else not bool(item))
        try:
            return value.map(lambda item: np.nan if pd.isna(item) else not bool(item))
        except (TypeError, ValueError) as exc:
            raise FormulaError("Cannot apply 'not' to this column.") from exc
    if pd.isna(value):
        return np.nan
    return not bool(value)


def _safe_binop(function: Callable[[Any, Any], Any], left: Any, right: Any) -> Any:
    series = _is_series(left) or _is_series(right)
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            result = function(left, right)
    except ZeroDivisionError:
        if series:
            index = left.index if _is_series(left) else right.index
            return pd.Series(np.nan, index=index, dtype=float)
        return np.nan
    except (TypeError, ValueError) as exc:
        raise FormulaError(f"Invalid arithmetic: {exc}") from exc
    if series and isinstance(result, pd.Series):
        if function in (operator.floordiv, operator.mod):
            if _is_series(right):
                zero = pd.to_numeric(right, errors="coerce").reindex(result.index).eq(0).to_numpy()
            else:
                try:
                    zero = float(right) == 0.0
                except (TypeError, ValueError):
                    zero = False
            result = result.mask(zero, np.nan)
        return result.replace([np.inf, -np.inf], np.nan)
    if isinstance(result, (float, np.floating)) and np.isinf(result):
        return np.nan
    return result


def _membership_values(value: Any) -> list[Any]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (pd.Series, np.ndarray, list, tuple, set, frozenset, dict)):
        return list(value)
    try:
        return list(value)
    except TypeError:
        return [value]


def _where(condition: Any, when_true: Any, when_false: Any) -> Any:
    if _is_series(condition):
        if not _is_series(when_true):
            when_true = pd.Series(when_true, index=condition.index)
        if not _is_series(when_false):
            when_false = pd.Series(when_false, index=condition.index)
        return when_true.where(condition, when_false)
    if pd.isna(condition):
        return np.nan
    return when_true if bool(condition) else when_false


def _safe_round(value: Any, decimals: int = 0) -> Any:
    return np.round(value, decimals)


def _zscore(value: Any) -> Any:
    if _is_series(value):
        std = value.std(ddof=1)
        if not std or pd.isna(std):
            return pd.Series(np.nan, index=value.index)
        return (value - value.mean()) / std
    return 0.0


def _normalize(value: Any) -> Any:
    if _is_series(value):
        minimum, maximum = value.min(), value.max()
        if maximum == minimum:
            return pd.Series(np.nan, index=value.index)
        return (value - minimum) / (maximum - minimum)
    return 0.0


def _rank(value: Any) -> Any:
    if _is_series(value):
        return value.rank(method="average")
    return 1.0


def _is_missing_scalar(value: Any) -> bool:
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(result) if np.isscalar(result) else False


def _concat(*values: Any) -> Any:
    index = next((v.index for v in values if _is_series(v)), None)
    if index is None:
        if any(_is_missing_scalar(value) for value in values):
            return np.nan
        return "".join(str(value) for value in values)
    frames: list[pd.Series] = []
    for value in values:
        if _is_series(value):
            frames.append(value.reindex(index).astype("string"))
        elif _is_missing_scalar(value):
            frames.append(pd.Series([pd.NA] * len(index), index=index, dtype="string"))
        else:
            frames.append(pd.Series([str(value)] * len(index), index=index, dtype="string"))
    result = frames[0]
    for frame in frames[1:]:
        result = result + frame
    return result


def _contains(value: Any, pattern: str, case: bool = True, regex: bool = False) -> Any:
    if _is_series(value):
        return value.astype("string").str.contains(str(pattern), case=case, regex=regex, na=False)
    if _is_missing_scalar(value):
        return False
    text = str(value)
    needle = str(pattern)
    if regex:
        return re.search(needle, text, 0 if case else re.IGNORECASE) is not None
    if case:
        return needle in text
    return needle.lower() in text.lower()


def _starts_with(value: Any, prefix: str, case: bool = True) -> Any:
    if _is_series(value):
        return value.astype("string").str.contains(rf"^{re.escape(str(prefix))}", case=case, regex=True, na=False)
    if _is_missing_scalar(value):
        return False
    text, needle = str(value), str(prefix)
    if case:
        return text.startswith(needle)
    return text.lower().startswith(needle.lower())


def _ends_with(value: Any, suffix: str, case: bool = True) -> Any:
    if _is_series(value):
        return value.astype("string").str.contains(rf"{re.escape(str(suffix))}$", case=case, regex=True, na=False)
    if _is_missing_scalar(value):
        return False
    text, needle = str(value), str(suffix)
    if case:
        return text.endswith(needle)
    return text.lower().endswith(needle.lower())


def _lower(value: Any) -> Any:
    if _is_series(value):
        return value.astype("string").str.lower()
    return np.nan if _is_missing_scalar(value) else str(value).lower()


def _upper(value: Any) -> Any:
    if _is_series(value):
        return value.astype("string").str.upper()
    return np.nan if _is_missing_scalar(value) else str(value).upper()


def _strip(value: Any) -> Any:
    if _is_series(value):
        return value.astype("string").str.strip()
    return np.nan if _is_missing_scalar(value) else str(value).strip()


def _replace(value: Any, old: str, new: str) -> Any:
    if _is_series(value):
        return value.astype("string").str.replace(str(old), str(new), regex=False)
    return np.nan if _is_missing_scalar(value) else str(value).replace(str(old), str(new))


def _if_missing(value: Any, replacement: Any) -> Any:
    if _is_series(value):
        return value.fillna(replacement)
    return replacement if pd.isna(value) else value


def _functions() -> dict[str, Callable[..., Any]]:
    return {
        "col": lambda name: None,
        "Q": lambda name: None,
        "where": _where,
        "ifelse": _where,
        "if_missing": _if_missing,
        "is_missing": pd.isna,
        "isnull": pd.isna,
        "isna": pd.isna,
        "notnull": pd.notna,
        "notmissing": pd.notna,
        "abs": np.abs,
        "sqrt": np.sqrt,
        "log": np.log,
        "ln": np.log,
        "log10": np.log10,
        "log2": np.log2,
        "pow": np.power,
        "exp": np.exp,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "floor": np.floor,
        "ceil": np.ceil,
        "round": _safe_round,
        "minimum": np.minimum,
        "maximum": np.maximum,
        "min": np.minimum,
        "max": np.maximum,
        "mean": lambda v: v.mean() if _is_series(v) else v,
        "median": lambda v: v.median() if _is_series(v) else v,
        "std": lambda v: v.std() if _is_series(v) else 0.0,
        "var": lambda v: v.var() if _is_series(v) else 0.0,
        "sum": lambda v: v.sum() if _is_series(v) else v,
        "count": lambda v: v.count() if _is_series(v) else int(not pd.isna(v)),
        "quantile": lambda v, q: v.quantile(q) if _is_series(v) else v,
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
        "year": lambda v: pd.to_datetime(v).dt.year if _is_series(v) else pd.to_datetime(v).year,
        "month": lambda v: pd.to_datetime(v).dt.month if _is_series(v) else pd.to_datetime(v).month,
        "day": lambda v: pd.to_datetime(v).dt.day if _is_series(v) else pd.to_datetime(v).day,
        "today": pd.Timestamp.today,
        "row": lambda: None,
    }


_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_KEYWORDS = {
    "contains": {"case", "regex"},
    "startswith": {"case"},
    "endswith": {"case"},
    "round": {"decimals"},
}

_CMPOPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


class _Evaluator:
    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df
        self.functions = _functions()
        self.functions["col"] = self._column
        self.functions["Q"] = self._column
        self.functions["row"] = lambda: pd.Series(np.arange(1, len(self.df) + 1), index=self.df.index)

    def _column(self, name: str) -> pd.Series:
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
        return method(node)  # type: ignore[no-any-return]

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
        op = _BINOPS.get(type(node.op))
        if op is None:
            raise FormulaError("Unsupported operator.")
        return _safe_binop(op, self.visit(node.left), self.visit(node.right))

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        value = self.visit(node.operand)
        if isinstance(node.op, ast.USub):
            return -value
        if isinstance(node.op, ast.UAdd):
            return value
        if isinstance(node.op, ast.Not):
            return _logical_not(value)
        raise FormulaError("Unsupported unary operator.")

    def visit_BoolOp(self, node: ast.BoolOp) -> Any:
        result = self.visit(node.values[0])
        for operand in node.values[1:]:
            if not _is_series(result):
                if isinstance(node.op, ast.And) and not bool(result):
                    return False
                if isinstance(node.op, ast.Or) and bool(result):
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
                if _is_series(left):
                    piece = left.isin(_membership_values(right))
                elif _is_series(right):
                    piece = right.isin([left])
                else:
                    piece = left in right
            elif isinstance(op_node, ast.NotIn):
                if _is_series(left):
                    piece = ~left.isin(_membership_values(right))
                elif _is_series(right):
                    piece = ~right.isin([left])
                else:
                    piece = left not in right
            elif isinstance(op_node, (ast.Is, ast.IsNot)):
                if right is None:
                    piece = pd.isna(left)
                elif left is None:
                    piece = pd.isna(right)
                else:
                    piece = (left is right)
                if isinstance(op_node, ast.IsNot):
                    piece = _logical_not(piece) if not _is_series(piece) else ~piece
            else:
                op = _CMPOPS.get(type(op_node))
                if op is None:
                    raise FormulaError("Unsupported comparison.")
                piece = op(left, right)
            result = _logical_and(result, piece)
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
        args = [self.visit(arg) for arg in node.args]
        try:
            result = function(*args, **keywords)
        except FormulaError:
            raise
        except Exception as exc:
            raise FormulaError(f"Error calling {node.func.id}: {exc}") from exc
        return _series_or_scalar(result, self.df.index)

    def visit_Attribute(self, node: ast.Attribute) -> Any:
        raise FormulaError("Attribute access is not allowed in formulas.")

    def visit_Subscript(self, node: ast.Subscript) -> Any:
        raise FormulaError("Subscript access is not allowed in formulas.")


def evaluate_formula(df: pd.DataFrame, expression: str) -> Any:
    if not expression or not expression.strip():
        raise FormulaError("Formula is empty.")
    evaluator = _Evaluator(df)
    result = evaluator.evaluate(expression)
    result = _series_or_scalar(result, df.index)
    if isinstance(result, np.ndarray) and result.ndim != 1:
        raise FormulaError("Formula must produce a single column.")
    return result


def formula_to_series(df: pd.DataFrame, expression: str, name: str | None = None) -> pd.Series:
    result = evaluate_formula(df, expression)
    if isinstance(result, pd.Series):
        series = result
    else:
        series = pd.Series([result] * len(df), index=df.index)
    if name:
        series = series.copy()
        series.name = name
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
            node.keywords = [self.visit(keyword) for keyword in node.keywords]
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


def validate_formula(df: pd.DataFrame, expression: str) -> tuple[bool, str]:
    try:
        result = evaluate_formula(df, expression)
        if isinstance(result, pd.Series):
            return True, f"Valid: {len(result)} rows, {int(result.isna().sum())} missing"
        return True, f"Valid: scalar value {result!r}"
    except Exception as exc:
        return False, str(exc)

def formula_dependencies(expression: str, columns: Iterable[str]) -> set[str]:
    """Return column names referenced by a formula."""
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
    """Topological order for formula columns; cycles are omitted."""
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
    """Return strongly connected components that contain a cycle."""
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
