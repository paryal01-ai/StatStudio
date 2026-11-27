from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FormulaEntry:
    name: str
    category: str
    signature: str
    description: str
    example: str


FORMULA_ENTRIES: tuple[FormulaEntry, ...] = (
    FormulaEntry("abs", "Math", "abs(value)", "Absolute value.", 'abs(col("x"))'),
    FormulaEntry("sqrt", "Math", "sqrt(value)", "Square root.", 'sqrt(col("x"))'),
    FormulaEntry("exp", "Math", "exp(value)", "Exponential, e raised to the value.", 'exp(col("x"))'),
    FormulaEntry("log", "Math", "log(value)", "Natural logarithm.", 'log(col("x"))'),
    FormulaEntry("ln", "Math", "ln(value)", "Natural logarithm.", 'ln(col("x"))'),
    FormulaEntry("log10", "Math", "log10(value)", "Base-10 logarithm.", 'log10(col("x"))'),
    FormulaEntry("log2", "Math", "log2(value)", "Base-2 logarithm.", 'log2(col("x"))'),
    FormulaEntry("pow", "Math", "value ** power", "Raise a value to a power.", 'col("x") ** 2'),
    FormulaEntry("floor", "Math", "floor(value)", "Round down to an integer.", 'floor(col("x"))'),
    FormulaEntry("ceil", "Math", "ceil(value)", "Round up to an integer.", 'ceil(col("x"))'),
    FormulaEntry("round", "Math", "round(value, decimals=0)", "Round to a number of decimal places.", 'round(col("x"), 2)'),
    FormulaEntry("minimum", "Math", "minimum(a, b)", "Smaller of two values.", 'minimum(col("x"), col("y"))'),
    FormulaEntry("maximum", "Math", "maximum(a, b)", "Larger of two values.", 'maximum(col("x"), col("y"))'),
    FormulaEntry("min", "Math", "min(a, b)", "Smaller of two values.", 'min(col("x"), col("y"))'),
    FormulaEntry("max", "Math", "max(a, b)", "Larger of two values.", 'max(col("x"), col("y"))'),
    FormulaEntry("sin", "Math", "sin(value)", "Sine in radians.", 'sin(col("x"))'),
    FormulaEntry("cos", "Math", "cos(value)", "Cosine in radians.", 'cos(col("x"))'),
    FormulaEntry("tan", "Math", "tan(value)", "Tangent in radians.", 'tan(col("x"))'),
    FormulaEntry("mean", "Statistical", "mean(value)", "Mean of a column.", 'mean(col("x"))'),
    FormulaEntry("median", "Statistical", "median(value)", "Median of a column.", 'median(col("x"))'),
    FormulaEntry("std", "Statistical", "std(value)", "Sample standard deviation.", 'std(col("x"))'),
    FormulaEntry("var", "Statistical", "var(value)", "Sample variance.", 'var(col("x"))'),
    FormulaEntry("sum", "Statistical", "sum(value)", "Sum of a column.", 'sum(col("x"))'),
    FormulaEntry("count", "Statistical", "count(value)", "Count of nonmissing values.", 'count(col("x"))'),
    FormulaEntry("quantile", "Statistical", "quantile(value, q)", "Quantile from 0 to 1.", 'quantile(col("x"), 0.9)'),
    FormulaEntry("zscore", "Statistical", "zscore(value)", "Standardize values using the column mean and standard deviation.", 'zscore(col("x"))'),
    FormulaEntry("normalize", "Statistical", "normalize(value)", "Scale values to the range 0 to 1.", 'normalize(col("x"))'),
    FormulaEntry("rank", "Statistical", "rank(value)", "Average rank of each value.", 'rank(col("x"))'),
    FormulaEntry("where", "Conditional", "where(condition, when_true, when_false)", "Choose one of two values based on a condition.", 'where(col("x") > 0, "positive", "not positive")'),
    FormulaEntry("ifelse", "Conditional", "ifelse(condition, when_true, when_false)", "Alias for where.", 'ifelse(col("x") > 0, 1, 0)'),
    FormulaEntry("is_missing", "Missing", "is_missing(value)", "True when a value is missing.", 'is_missing(col("x"))'),
    FormulaEntry("isnull", "Missing", "isnull(value)", "True when a value is missing.", 'isnull(col("x"))'),
    FormulaEntry("notnull", "Missing", "notnull(value)", "True when a value is not missing.", 'notnull(col("x"))'),
    FormulaEntry("notmissing", "Missing", "notmissing(value)", "True when a value is not missing.", 'notmissing(col("x"))'),
    FormulaEntry("if_missing", "Missing", "if_missing(value, replacement)", "Replace missing values.", 'if_missing(col("x"), 0)'),
    FormulaEntry("concat", "Text", "concat(text1, text2, ...)", "Join text values.", 'concat(col("first"), " ", col("last"))'),
    FormulaEntry("lower", "Text", "lower(text)", "Convert text to lowercase.", 'lower(col("name"))'),
    FormulaEntry("upper", "Text", "upper(text)", "Convert text to uppercase.", 'upper(col("name"))'),
    FormulaEntry("strip", "Text", "strip(text)", "Remove leading and trailing spaces.", 'strip(col("name"))'),
    FormulaEntry("contains", "Text", "contains(text, pattern, case=True, regex=False)", "Test whether text contains a pattern.", 'contains(col("name"), "inc", case=False)'),
    FormulaEntry("startswith", "Text", "startswith(text, prefix, case=True)", "Test whether text starts with a prefix.", 'startswith(col("code"), "A")'),
    FormulaEntry("endswith", "Text", "endswith(text, suffix, case=True)", "Test whether text ends with a suffix.", 'endswith(col("code"), "_01")'),
    FormulaEntry("replace", "Text", "replace(text, old, new)", "Replace literal text.", 'replace(col("name"), "Inc", "LLC")'),
    FormulaEntry("year", "Date and Time", "year(value)", "Extract the year.", 'year(col("date"))'),
    FormulaEntry("month", "Date and Time", "month(value)", "Extract the month.", 'month(col("date"))'),
    FormulaEntry("day", "Date and Time", "day(value)", "Extract the day of month.", 'day(col("date"))'),
    FormulaEntry("today", "Date and Time", "today()", "Current date.", "today()"),
    FormulaEntry("row", "Row and Table", "row()", "One-based row number.", "row()"),
    FormulaEntry("col", "Row and Table", 'col("name")', "Reference a column.", 'col("x")'),
)


def entries_by_category(columns: list[str] | None = None) -> dict[str, list[FormulaEntry | tuple[str, str]]]:
    grouped: dict[str, list[FormulaEntry | tuple[str, str]]] = {}
    for entry in FORMULA_ENTRIES:
        grouped.setdefault(entry.category, []).append(entry)
    if columns:
        grouped["Columns"] = [(column, f'col("{column}")') for column in columns]
    return grouped
