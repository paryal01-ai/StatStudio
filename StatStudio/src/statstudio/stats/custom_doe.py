from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np
import polars as pl
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats as _scipy_stats
from statsmodels.stats.anova import anova_lm

from statstudio.core import dtypes
from statstudio.core.table import DataTable
from statstudio.stats.common import display_formula, p_stars
from statstudio.stats.profiler import ProfilerFactor, ProfilerGoal, ProfilerSession
from statstudio.stats.results import AnalysisResult

CRITERIA = ("D", "A", "I")
MAX_CANDIDATES = 12000
CONTINUOUS_LEVELS = (-1.0, -2.0 / 3.0, -1.0 / 3.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)
MOMENT_LEVELS = tuple(float(value) for value in np.linspace(-1.0, 1.0, 11))


def _metric_frame(rows: Sequence[tuple[Any, Any]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "Metric": [str(metric) for metric, _ in rows],
            "Value": pl.Series([value for _, value in rows], dtype=pl.Object),
        }
    )


def _abs_correlation(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.shape[1] == 0 or values.shape[0] == 0:
        return np.zeros((values.shape[1], values.shape[1]))
    centered = values - values.mean(axis=0)
    scale = values.std(axis=0)
    denominator = np.outer(scale, scale) * values.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = (centered.T @ centered) / denominator
    correlation = np.abs(correlation)
    correlation[~np.isfinite(correlation)] = 0.0
    return correlation


@dataclass
class CustomFactor:
    name: str
    role: str = "continuous"
    low: float = -1.0
    high: float = 1.0
    levels: list[str] = field(default_factory=list)
    units: str = ""

    def __post_init__(self) -> None:
        self.name = str(self.name).strip()
        self.role = str(self.role).strip().lower()
        if self.role in {"nominal", "categorical"}:
            self.role = "categorical"
        elif self.role in {"block", "blocking"}:
            self.role = "blocking"
        elif self.role != "continuous":
            raise ValueError(f"Unknown factor role: {self.role}")
        self.levels = [str(level).strip() for level in self.levels if str(level).strip()]
        self.units = str(self.units or "")

    @property
    def center(self) -> float:
        return (float(self.low) + float(self.high)) / 2

    @property
    def half_range(self) -> float:
        return (float(self.high) - float(self.low)) / 2

    def actual(self, coded: float) -> float:
        return self.center + float(coded) * self.half_range

    def coded(self, actual: float) -> float:
        if self.half_range == 0:
            return 0.0
        return (float(actual) - self.center) / self.half_range

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["center"] = self.center
        payload["half_range"] = self.half_range
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CustomFactor":
        known = {item.name for item in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{key: value for key, value in payload.items() if key in known})


@dataclass
class ResponseSpec:
    name: str
    goal: str = "None"
    lower: float | None = None
    upper: float | None = None
    target: float | None = None
    importance: float = 1.0
    units: str = ""

    def __post_init__(self) -> None:
        self.name = str(self.name).strip()
        self.goal = str(self.goal or "None").strip().title()
        self.importance = float(self.importance)
        self.units = str(self.units or "")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ResponseSpec":
        known = {item.name for item in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{key: value for key, value in payload.items() if key in known})


@dataclass
class LinearConstraint:
    coefficients: dict[str, float] = field(default_factory=dict)
    relation: str = "<="
    bound: float = 0.0

    def __post_init__(self) -> None:
        self.coefficients = {str(name): float(value) for name, value in self.coefficients.items()}
        self.relation = str(self.relation or "<=").strip()
        if self.relation not in {"<=", ">=", "="}:
            raise ValueError("Constraint relation must be <=, >=, or =.")
        self.bound = float(self.bound)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "LinearConstraint":
        known = {item.name for item in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{key: value for key, value in payload.items() if key in known})


@dataclass
class CustomDesignSpec:
    factors: list[CustomFactor] = field(default_factory=list)
    responses: list[ResponseSpec] = field(default_factory=list)
    terms: list[str] = field(default_factory=list)
    criterion: str = "D"
    runs: int = 12
    center_points: int = 0
    replicate_runs: int = 0
    block_size: int = 0
    randomize: bool = True
    seed: int = 42
    starts: int = 20
    constraints: list[LinearConstraint] = field(default_factory=list)
    name: str = ""

    def __post_init__(self) -> None:
        self.factors = [item if isinstance(item, CustomFactor) else CustomFactor.from_dict(item) for item in self.factors]
        self.responses = [item if isinstance(item, ResponseSpec) else ResponseSpec.from_dict(item) for item in self.responses]
        self.constraints = [item if isinstance(item, LinearConstraint) else LinearConstraint.from_dict(item) for item in self.constraints]
        self.terms = [str(term).strip() for term in self.terms if str(term).strip()]
        self.criterion = str(self.criterion or "D").strip().upper()
        self.runs = int(self.runs)
        self.center_points = int(self.center_points)
        self.replicate_runs = int(self.replicate_runs)
        self.block_size = int(self.block_size)
        self.seed = int(self.seed)
        self.starts = int(self.starts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "factors": [factor.to_dict() for factor in self.factors],
            "responses": [response.to_dict() for response in self.responses],
            "terms": list(self.terms),
            "criterion": self.criterion,
            "runs": self.runs,
            "center_points": self.center_points,
            "replicate_runs": self.replicate_runs,
            "block_size": self.block_size,
            "randomize": bool(self.randomize),
            "seed": self.seed,
            "starts": self.starts,
            "constraints": [constraint.to_dict() for constraint in self.constraints],
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CustomDesignSpec":
        return cls(
            factors=[CustomFactor.from_dict(item) for item in payload.get("factors", [])],
            responses=[ResponseSpec.from_dict(item) for item in payload.get("responses", [])],
            terms=list(payload.get("terms", [])),
            criterion=payload.get("criterion", "D"),
            runs=payload.get("runs", 12),
            center_points=payload.get("center_points", 0),
            replicate_runs=payload.get("replicate_runs", 0),
            block_size=payload.get("block_size", 0),
            randomize=bool(payload.get("randomize", True)),
            seed=payload.get("seed", 42),
            starts=payload.get("starts", 20),
            constraints=[LinearConstraint.from_dict(item) for item in payload.get("constraints", [])],
            name=payload.get("name", ""),
        )


def default_terms(factors: Sequence[CustomFactor], include_interactions: bool = True, include_quadratic: bool = True) -> list[str]:
    names = [factor.name for factor in factors if factor.role != "blocking"]
    terms = list(names)
    if include_interactions:
        terms.extend(f"{first}*{second}" for first, second in itertools.combinations(names, 2))
    if include_quadratic:
        terms.extend(f"{factor.name}^2" for factor in factors if factor.role == "continuous")
    return terms


def _parse_term(term: str) -> list[tuple[str, int]]:
    text = str(term).strip()
    if not text:
        raise ValueError("Empty model term.")
    parts = [part.strip() for part in text.split("*")]
    parsed: list[tuple[str, int]] = []
    for part in parts:
        if not part:
            raise ValueError(f"Invalid model term: {term}")
        if part.endswith("^2"):
            name = part[:-2].strip()
            power = 2
        else:
            name = part
            power = 1
        if not name:
            raise ValueError(f"Invalid model term: {term}")
        parsed.append((name, power))
    if any(power == 2 for _, power in parsed) and len(parsed) > 1:
        raise ValueError(f"Quadratic terms cannot be combined with interactions: {term}")
    if len({name for name, _ in parsed}) != len(parsed):
        raise ValueError(f"Repeated factor in model term: {term}")
    return parsed


def normalize_terms(factors: Sequence[CustomFactor], terms: Sequence[str] | None) -> list[str]:
    factor_map = {factor.name: factor for factor in factors}
    source = [str(term).strip() for term in (terms or []) if str(term).strip()]
    if not source:
        source = default_terms(factors)
    normalized: list[str] = []
    for term in source:
        parsed = _parse_term(term)
        for name, power in parsed:
            factor = factor_map.get(name)
            if factor is None:
                raise ValueError(f"Unknown factor in model term {term!r}: {name}")
            if factor.role == "blocking":
                raise ValueError(f"Blocking factor {name!r} is added automatically.")
            if power == 2 and factor.role != "continuous":
                raise ValueError(f"Quadratic terms require a continuous factor: {term}")
        canonical = "*".join(f"{name}^2" if power == 2 else name for name, power in parsed)
        if canonical not in normalized:
            normalized.append(canonical)
    if not normalized:
        raise ValueError("Select at least one model term.")
    return normalized


def _validate_spec(spec: CustomDesignSpec) -> None:
    if not spec.factors:
        raise ValueError("Define at least one factor.")
    names = [factor.name for factor in spec.factors]
    if any(not name for name in names):
        raise ValueError("Every factor needs a name.")
    if len(set(names)) != len(names):
        raise ValueError("Factor names must be unique.")
    if any("*" in name or "^" in name or ":" in name for name in names):
        raise ValueError("Factor names cannot contain *, ^, or :.")
    continuous = [factor for factor in spec.factors if factor.role == "continuous"]
    categorical = [factor for factor in spec.factors if factor.role == "categorical"]
    blocking = [factor for factor in spec.factors if factor.role == "blocking"]
    if len(blocking) > 1:
        raise ValueError("Only one blocking factor is supported.")
    if not continuous and not categorical:
        raise ValueError("Define at least one continuous or categorical factor.")
    for factor in continuous:
        if not math.isfinite(float(factor.low)) or not math.isfinite(float(factor.high)):
            raise ValueError(f"Factor {factor.name}: enter finite low and high levels.")
        if float(factor.high) <= float(factor.low):
            raise ValueError(f"Factor {factor.name}: high level must be greater than low level.")
    for factor in categorical + blocking:
        if len(factor.levels) < 2:
            raise ValueError(f"Factor {factor.name}: define at least two levels.")
        if len(set(factor.levels)) != len(factor.levels):
            raise ValueError(f"Factor {factor.name}: levels must be unique.")
    if not spec.responses:
        raise ValueError("Define at least one response.")
    response_names = [response.name for response in spec.responses]
    if any(not name for name in response_names):
        raise ValueError("Every response needs a name.")
    if len(set(response_names)) != len(response_names):
        raise ValueError("Response names must be unique.")
    overlap = set(response_names) & set(names)
    if overlap:
        raise ValueError(f"Response names overlap factor names: {', '.join(sorted(overlap))}")
    for response in spec.responses:
        if response.goal not in {"None", "Maximize", "Minimize", "Match Target"}:
            raise ValueError(f"Response {response.name}: unsupported goal {response.goal!r}.")
        if response.importance <= 0:
            raise ValueError(f"Response {response.name}: importance must be positive.")
    if spec.criterion not in CRITERIA:
        raise ValueError("Optimality criterion must be D, A, or I.")
    if spec.runs < 1:
        raise ValueError("Number of runs must be at least one.")
    if spec.center_points < 0 or spec.replicate_runs < 0:
        raise ValueError("Center and replicate runs cannot be negative.")
    if spec.center_points and not continuous:
        raise ValueError("Center points require at least one continuous factor.")
    if spec.block_size < 0:
        raise ValueError("Block size cannot be negative.")
    if spec.starts < 1:
        raise ValueError("Number of starts must be at least one.")
    continuous_names = {factor.name for factor in continuous}
    for constraint in spec.constraints:
        unknown = set(constraint.coefficients) - continuous_names
        if unknown:
            raise ValueError(f"Linear constraints can only use continuous factors: {', '.join(sorted(unknown))}")
        if not any(abs(value) > 0 for value in constraint.coefficients.values()):
            raise ValueError("Each linear constraint needs at least one non-zero coefficient.")


def _factor_map(factors: Sequence[CustomFactor]) -> dict[str, CustomFactor]:
    return {factor.name: factor for factor in factors}


def _basis_columns(factor: CustomFactor, rows: Sequence[dict[str, Any]]) -> list[tuple[str, np.ndarray]]:
    if factor.role == "continuous":
        values = np.array([factor.coded(row[factor.name]) for row in rows], dtype=float)
        return [(factor.name, values)]
    if factor.role == "categorical":
        values = np.array([str(row[factor.name]) for row in rows], dtype=object)
        unknown = sorted(set(values) - set(str(level) for level in factor.levels))
        if unknown:
            raise ValueError(
                f"Categorical factor {factor.name!r} contains undeclared level(s): {', '.join(unknown)}."
            )
        reference = factor.levels[-1]
        columns: list[tuple[str, np.ndarray]] = []
        for level in factor.levels[:-1]:
            coded = np.where(values == level, 1.0, np.where(values == reference, -1.0, 0.0))
            columns.append((f"{factor.name}[{level}]", coded.astype(float)))
        return columns
    raise ValueError(f"Blocking factor {factor.name!r} is not a model term.")


def _term_column_count(factor: CustomFactor, power: int) -> int:
    if power == 2:
        return 1
    if factor.role == "continuous":
        return 1
    if factor.role == "categorical":
        return max(0, len(factor.levels) - 1)
    return 0


def model_term_count(factors: Sequence[CustomFactor], terms: Sequence[str]) -> int:
    factor_map = _factor_map(factors)
    count = 1
    for term in terms:
        columns = 1
        for name, power in _parse_term(term):
            columns *= _term_column_count(factor_map[name], power)
        count += columns
    return count


def _block_spec(spec: CustomDesignSpec, total_runs: int) -> tuple[str | None, list[str]]:
    blocking = [factor for factor in spec.factors if factor.role == "blocking"]
    if blocking:
        factor = blocking[0]
        return factor.name, list(factor.levels)
    if spec.block_size > 0:
        count = max(2, int(math.ceil(total_runs / spec.block_size)))
        return "Block", [f"Block {index}" for index in range(1, count + 1)]
    return None, []


def _constraint_ok(row: dict[str, Any], constraints: Sequence[LinearConstraint]) -> bool:
    for constraint in constraints:
        value = sum(float(coefficient) * float(row.get(name, 0.0)) for name, coefficient in constraint.coefficients.items())
        tolerance = 1e-9 * max(1.0, abs(constraint.bound))
        if constraint.relation == "<=" and value > constraint.bound + tolerance:
            return False
        if constraint.relation == ">=" and value < constraint.bound - tolerance:
            return False
        if constraint.relation == "=" and abs(value - constraint.bound) > tolerance:
            return False
    return True


def _candidate_rows(
    spec: CustomDesignSpec,
    rng: np.random.Generator,
    levels: Sequence[float] = CONTINUOUS_LEVELS,
) -> list[dict[str, Any]]:
    continuous = [factor for factor in spec.factors if factor.role == "continuous"]
    categorical = [factor for factor in spec.factors if factor.role == "categorical"]
    continuous_levels = [list(levels) for _ in continuous]
    categorical_levels = [list(factor.levels) for factor in categorical]
    lengths = [len(levels) for levels in continuous_levels + categorical_levels]
    total = math.prod(lengths) if lengths else 1
    combos: list[tuple[Any, ...]] = []
    if total <= MAX_CANDIDATES:
        combos = list(itertools.product(*(continuous_levels + categorical_levels)))
    else:
        seen: set[tuple[Any, ...]] = set()
        samples = [
            tuple(0.0 for _ in continuous) + tuple(levels[0] for levels in categorical_levels),
            tuple(-1.0 for _ in continuous) + tuple(levels[-1] for levels in categorical_levels),
            tuple(1.0 for _ in continuous) + tuple(levels[0] for levels in categorical_levels),
        ]
        for combo in samples:
            seen.add(combo)
        while len(seen) < MAX_CANDIDATES:
            combo = tuple(
                rng.choice(levels)
                for levels in continuous_levels + categorical_levels
            )
            seen.add(combo)
        combos = list(seen)
    rows: list[dict[str, Any]] = []
    seen_rows: set[tuple[Any, ...]] = set()
    for combo in combos:
        row: dict[str, Any] = {}
        offset = 0
        for factor in continuous:
            row[factor.name] = factor.actual(float(combo[offset]))
            offset += 1
        for factor in categorical:
            row[factor.name] = str(combo[offset])
            offset += 1
        key = tuple(row[factor.name] for factor in continuous + categorical)
        if key in seen_rows or not _constraint_ok(row, spec.constraints):
            continue
        seen_rows.add(key)
        rows.append(row)
    if not rows:
        raise ValueError("No candidate runs satisfy the factor constraints.")
    return rows


def _model_matrix(
    rows: Sequence[dict[str, Any]],
    factors: Sequence[CustomFactor],
    terms: Sequence[str],
    *,
    block_values: Sequence[Any] | None = None,
    block_name: str | None = None,
    block_levels: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    if not rows:
        raise ValueError("No design rows to evaluate.")
    factor_map = _factor_map(factors)
    columns: list[np.ndarray] = [np.ones(len(rows), dtype=float)]
    labels: list[str] = ["Intercept"]
    for term in terms:
        term_columns: list[tuple[str, np.ndarray]] = [("", np.ones(len(rows), dtype=float))]
        for name, power in _parse_term(term):
            factor = factor_map[name]
            if power == 2:
                values = np.array([factor.coded(row[name]) ** 2 for row in rows], dtype=float)
                term_columns = [
                    (f"{label}*{name}^2" if label else f"{name}^2", current * values)
                    for label, current in term_columns
                ]
            else:
                basis = _basis_columns(factor, rows)
                expanded = []
                for left_label, left_values in term_columns:
                    for right_label, right_values in basis:
                        label = f"{left_label}*{right_label}" if left_label else right_label
                        expanded.append((label, left_values * right_values))
                term_columns = expanded
        for label, values in term_columns:
            labels.append(label)
            columns.append(values)
    if block_values is not None and block_name:
        levels = list(block_levels or [])
        if not levels:
            levels = list(dict.fromkeys(str(value) for value in block_values))
        values = np.array([str(value) for value in block_values], dtype=object)
        for level in levels[1:]:
            labels.append(f"{block_name}[{level}]")
            columns.append((values == level).astype(float))
    return np.column_stack(columns), labels


def _moment_matrix(
    candidates: Sequence[dict[str, Any]],
    factors: Sequence[CustomFactor],
    terms: Sequence[str],
    *,
    block_name: str | None = None,
    block_levels: Sequence[str] | None = None,
) -> np.ndarray:
    if block_name and block_levels:
        expanded: list[dict[str, Any]] = []
        block_values: list[str] = []
        for row in candidates:
            for level in block_levels:
                payload = dict(row)
                payload[block_name] = level
                expanded.append(payload)
                block_values.append(level)
        matrix, _ = _model_matrix(
            expanded,
            factors,
            terms,
            block_values=block_values,
            block_name=block_name,
            block_levels=block_levels,
        )
    else:
        matrix, _ = _model_matrix(candidates, factors, terms)
    return matrix.T @ matrix / max(1, len(matrix))


def _score(matrix: np.ndarray, criterion: str, moment: np.ndarray | None = None) -> float:
    if matrix.size == 0 or matrix.shape[0] < 2:
        return -np.inf
    gram = matrix.T @ matrix
    try:
        sign, logdet = np.linalg.slogdet(gram)
    except Exception:
        return -np.inf
    if sign <= 0 or not np.isfinite(logdet):
        return -np.inf
    try:
        factor = np.linalg.cholesky(gram)
    except np.linalg.LinAlgError:
        return -np.inf
    diagonal = np.diag(factor)
    if diagonal.min() <= 1e-9 * max(1.0, diagonal.max()):
        return -np.inf
    if criterion == "D":
        return float(logdet)
    try:
        if int(np.linalg.matrix_rank(gram)) < gram.shape[0]:
            return -np.inf
        inverse = np.linalg.inv(gram)
    except Exception:
        return -np.inf
    if criterion == "A":
        return -float(np.trace(inverse))
    if moment is None:
        return -np.inf
    return -float(np.trace(moment @ inverse))


def _design_matrix(
    design: Sequence[dict[str, Any]],
    factors: Sequence[CustomFactor],
    terms: Sequence[str],
    block_name: str | None,
    block_levels: Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    block_values = [row.get(block_name) for row in design] if block_name else None
    return _model_matrix(
        design,
        factors,
        terms,
        block_values=block_values,
        block_name=block_name,
        block_levels=block_levels,
    )


def _score_design(
    design: Sequence[dict[str, Any]],
    factors: Sequence[CustomFactor],
    terms: Sequence[str],
    criterion: str,
    moment: np.ndarray,
    block_name: str | None,
    block_levels: Sequence[str],
) -> float:
    matrix, _ = _design_matrix(design, factors, terms, block_name, block_levels)
    return _score(matrix, criterion, moment)


def _balanced_block_labels(count: int, levels: Sequence[str], rng: np.random.Generator) -> list[str]:
    labels = [levels[index % len(levels)] for index in range(count)]
    rng.shuffle(labels)
    return labels


def _assign_blocks(
    design: Sequence[dict[str, Any]],
    block_name: str | None,
    block_levels: Sequence[str],
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    result = [dict(row) for row in design]
    if not block_name:
        return result
    labels = _balanced_block_labels(len(result), block_levels, rng)
    for row, label in zip(result, labels):
        row[block_name] = label
    return result


def _evaluate_rows(
    rows: Sequence[dict[str, Any]],
    factors: Sequence[CustomFactor],
    terms: Sequence[str],
    criterion: str,
    candidates: Sequence[dict[str, Any]] | None = None,
    *,
    block_values: Sequence[Any] | None = None,
    block_name: str | None = None,
    block_levels: Sequence[str] | None = None,
) -> dict[str, Any]:
    full_matrix, labels = _model_matrix(
        rows,
        factors,
        terms,
        block_values=block_values,
        block_name=block_name,
        block_levels=block_levels,
    )
    core_matrix, _ = _model_matrix(rows, factors, terms)
    candidate_rows = list(candidates or rows)
    moment = _moment_matrix(
        candidate_rows,
        factors,
        terms,
        block_name=block_name,
        block_levels=block_levels,
    )
    gram = full_matrix.T @ full_matrix
    rank = int(np.linalg.matrix_rank(full_matrix))
    p = full_matrix.shape[1]
    n = full_matrix.shape[0]
    try:
        sign, logdet = np.linalg.slogdet(gram)
    except Exception:
        sign, logdet = 0.0, float("-inf")
    d_efficiency = float(100.0 * np.exp(logdet / p) / n) if sign > 0 and np.isfinite(logdet) else float("nan")
    try:
        condition = float(np.linalg.cond(gram))
        if rank < p or not np.isfinite(condition):
            raise np.linalg.LinAlgError("rank deficient")
        inverse = np.linalg.inv(gram)
        a_criterion = float(np.trace(inverse))
        i_criterion = float(np.trace(moment @ inverse))
    except Exception:
        a_criterion = float("inf")
        i_criterion = float("inf")
        condition = float("inf")
    model_columns = full_matrix[:, 1:] if full_matrix.shape[1] > 1 else full_matrix
    if model_columns.shape[1] > 1 and n > 1:
        correlation = _abs_correlation(model_columns)
        np.fill_diagonal(correlation, 0.0)
        max_correlation = float(correlation.max()) if correlation.size else float("nan")
    else:
        max_correlation = 0.0
    return {
        "runs": n,
        "model_columns": p,
        "treatment_columns": core_matrix.shape[1],
        "design_columns": full_matrix.shape[1],
        "rank": rank,
        "criterion": criterion,
        "d_efficiency": d_efficiency,
        "a_criterion": a_criterion,
        "i_criterion": i_criterion,
        "condition_number": condition,
        "max_correlation": max_correlation,
        "column_labels": labels,
    }


def _select_rows(
    candidates: Sequence[dict[str, Any]],
    count: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    indices = list(range(len(candidates)))
    rng.shuffle(indices)
    if count <= len(candidates):
        return [dict(candidates[index]) for index in indices[:count]]
    selected = [dict(candidates[index]) for index in indices]
    while len(selected) < count:
        selected.append(dict(candidates[int(rng.integers(0, len(candidates)))]))
    return selected


def _coordinate_exchange(
    initial: list[dict[str, Any]],
    candidates: Sequence[dict[str, Any]],
    factors: Sequence[CustomFactor],
    terms: Sequence[str],
    criterion: str,
    moment: np.ndarray,
    starts: int,
    rng: np.random.Generator,
    block_name: str | None = None,
    block_levels: Sequence[str] = (),
) -> list[dict[str, Any]]:
    best_design: list[dict[str, Any]] | None = None
    best_score = -np.inf
    for start_index in range(max(1, starts)):
        if start_index == 0:
            design = [dict(row) for row in initial]
        else:
            design = _select_rows(candidates, len(initial), rng)
        design = _assign_blocks(design, block_name, block_levels, rng)
        score = _score_design(design, factors, terms, criterion, moment, block_name, block_levels)
        improved = True
        passes = 0
        while improved and passes < 30:
            passes += 1
            improved = False
            for row_index in range(len(design)):
                current = design[row_index]
                for candidate in candidates:
                    if all(current.get(name) == candidate.get(name) for name in candidate):
                        continue
                    replacement = dict(candidate)
                    if block_name:
                        replacement[block_name] = current.get(block_name)
                    trial = list(design)
                    trial[row_index] = replacement
                    trial_score = _score_design(trial, factors, terms, criterion, moment, block_name, block_levels)
                    if trial_score > score + 1e-12:
                        design = trial
                        score = trial_score
                        current = replacement
                        improved = True
        if score > best_score:
            best_score = score
            best_design = [dict(row) for row in design]
    if best_design is None:
        raise ValueError("Could not construct a custom design.")
    return best_design


def _refine_design(
    design: list[dict[str, Any]],
    candidates: Sequence[dict[str, Any]],
    factors: Sequence[CustomFactor],
    terms: Sequence[str],
    criterion: str,
    moment: np.ndarray,
    fixed_indices: set[int],
    block_name: str | None = None,
    block_levels: Sequence[str] = (),
) -> list[dict[str, Any]]:
    result = [dict(row) for row in design]
    score = _score_design(result, factors, terms, criterion, moment, block_name, block_levels)
    improved = True
    passes = 0
    while improved and passes < 30:
        passes += 1
        improved = False
        for row_index in range(len(result)):
            if row_index in fixed_indices:
                continue
            current = result[row_index]
            for candidate in candidates:
                if all(current.get(name) == candidate.get(name) for name in candidate):
                    continue
                replacement = dict(candidate)
                if block_name:
                    replacement[block_name] = current.get(block_name)
                trial = list(result)
                trial[row_index] = replacement
                trial_score = _score_design(trial, factors, terms, criterion, moment, block_name, block_levels)
                if trial_score > score + 1e-12:
                    result = trial
                    score = trial_score
                    current = replacement
                    improved = True
    return result


def _center_candidates(rows: Sequence[dict[str, Any]], factors: Sequence[CustomFactor]) -> list[dict[str, Any]]:
    continuous = [factor for factor in factors if factor.role == "continuous"]
    centers = []
    for row in rows:
        if all(abs(factor.coded(row[factor.name])) <= 1e-9 for factor in continuous):
            centers.append(dict(row))
    return centers


def _add_centers(
    design: list[dict[str, Any]],
    candidates: Sequence[dict[str, Any]],
    factors: Sequence[CustomFactor],
    terms: Sequence[str],
    count: int,
    criterion: str,
    moment: np.ndarray,
    rng: np.random.Generator,
    block_name: str | None = None,
    block_levels: Sequence[str] = (),
) -> list[dict[str, Any]]:
    if count <= 0:
        return design
    centers = _center_candidates(candidates, factors)
    if not centers:
        raise ValueError("No center runs satisfy the factor constraints.")
    result = list(design)
    for _ in range(count):
        counts = {level: sum(row.get(block_name) == level for row in result) for level in block_levels}
        allowed = [level for level in block_levels if counts[level] == min(counts.values())] if block_name else [None]
        best_row = centers[0]
        best_score = -np.inf
        for center in centers:
            for level in allowed:
                payload = dict(center)
                if block_name:
                    payload[block_name] = level
                trial = result + [payload]
                score = _score_design(trial, factors, terms, criterion, moment, block_name, block_levels)
                if score > best_score:
                    best_score = score
                    best_row = payload
        result.append(dict(best_row))
    return result


def _add_replicates(
    design: list[dict[str, Any]],
    factors: Sequence[CustomFactor],
    terms: Sequence[str],
    count: int,
    criterion: str,
    moment: np.ndarray,
    block_name: str | None = None,
    block_levels: Sequence[str] = (),
) -> list[dict[str, Any]]:
    result = list(design)
    for _ in range(max(0, count)):
        best_index = 0
        best_score = -np.inf
        for index, row in enumerate(result):
            trial = result + [dict(row)]
            score = _score_design(trial, factors, terms, criterion, moment, block_name, block_levels)
            if score > best_score:
                best_score = score
                best_index = index
        result.append(dict(result[best_index]))
    return result


def build_custom_design(spec: CustomDesignSpec) -> DataTable:
    _validate_spec(spec)
    factors = list(spec.factors)
    terms = normalize_terms(factors, spec.terms)
    model_columns = model_term_count(factors, terms)
    total_requested = spec.runs + spec.center_points + spec.replicate_runs
    planned_block_name, planned_block_levels = _block_spec(spec, total_requested)
    block_columns = max(0, len(planned_block_levels) - 1) if planned_block_name else 0
    if planned_block_name and len(planned_block_levels) > total_requested:
        raise ValueError("The blocking factor has more levels than the requested total runs.")
    if planned_block_name and spec.runs < len(planned_block_levels):
        raise ValueError("The optimal design needs at least one run in every block.")
    if spec.runs < model_columns:
        raise ValueError(f"At least {model_columns} optimal runs are needed for the selected model terms.")
    if total_requested < model_columns + block_columns:
        raise ValueError(
            f"At least {model_columns + block_columns} total runs are needed for the model and blocks; "
            f"{total_requested} were requested."
        )
    rng = np.random.default_rng(spec.seed)
    candidates = _candidate_rows(spec, rng)
    moment_candidates = _candidate_rows(spec, np.random.default_rng(spec.seed + 1), MOMENT_LEVELS)
    block_name, block_levels = _block_spec(spec, total_requested)
    moment = _moment_matrix(
        moment_candidates,
        factors,
        terms,
        block_name=block_name,
        block_levels=block_levels,
    )
    initial = _select_rows(candidates, spec.runs, rng)
    design = _coordinate_exchange(
        initial,
        candidates,
        factors,
        terms,
        spec.criterion,
        moment,
        spec.starts,
        rng,
        block_name,
        block_levels,
    )
    point_types = ["Optimal"] * len(design)
    base_count = len(design)
    design = _add_centers(
        design,
        candidates,
        factors,
        terms,
        spec.center_points,
        spec.criterion,
        moment,
        rng,
        block_name,
        block_levels,
    )
    point_types.extend(["Center"] * spec.center_points)
    if spec.center_points:
        design = _refine_design(
            design,
            candidates,
            factors,
            terms,
            spec.criterion,
            moment,
            set(range(base_count, len(design))),
            block_name,
            block_levels,
        )
    design = _add_replicates(
        design,
        factors,
        terms,
        spec.replicate_runs,
        spec.criterion,
        moment,
        block_name,
        block_levels,
    )
    point_types.extend(["Replicate"] * spec.replicate_runs)
    total_runs = len(design)
    block_values = [row.get(block_name) for row in design] if block_name else None
    order = list(range(total_runs))
    if spec.randomize:
        rng.shuffle(order)
    design = [design[index] for index in order]
    point_types = [point_types[index] for index in order]
    if block_values is not None:
        block_values = [block_values[index] for index in order]
    factor_columns = [factor.name for factor in factors if factor.role != "blocking"]
    replicate_columns = list(factor_columns)
    if block_name and block_name not in factor_columns:
        factor_columns.append(block_name)
    response_names = [response.name for response in spec.responses]
    occurrence: dict[tuple[Any, ...], int] = {}
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(design, start=1):
        key = tuple(row.get(name) for name in replicate_columns)
        occurrence[key] = occurrence.get(key, 0) + 1
        payload: dict[str, Any] = {
            "Std Order": order[index - 1] + 1,
            "Run Order": index,
            "Replicate": occurrence[key],
            "Point Type": point_types[index - 1],
        }
        if block_name:
            payload[block_name] = row.get(block_name)
        for factor in factors:
            if factor.role != "blocking":
                payload[factor.name] = row.get(factor.name)
        for name in response_names:
            payload[name] = np.nan
        rows.append(payload)
    columns = ["Std Order", "Run Order", "Replicate", "Point Type"]
    if block_name:
        columns.append(block_name)
    columns.extend(factor.name for factor in factors if factor.role != "blocking")
    columns.extend(response_names)
    frame = pl.DataFrame(rows).select(columns)
    evaluation = _evaluate_rows(
        design,
        factors,
        terms,
        spec.criterion,
        moment_candidates,
        block_values=block_values,
        block_name=block_name,
        block_levels=block_levels,
    )
    design_payload = {
        "design_type": "Custom",
        "factors": [factor.to_dict() for factor in factors],
        "responses": [response.to_dict() for response in spec.responses],
        "terms": terms,
        "criterion": spec.criterion,
        "runs": spec.runs,
        "center_points": spec.center_points,
        "replicate_runs": spec.replicate_runs,
        "block_size": spec.block_size,
        "block_name": block_name,
        "block_levels": block_levels,
        "randomize": spec.randomize,
        "seed": spec.seed,
        "starts": spec.starts,
        "constraints": [constraint.to_dict() for constraint in spec.constraints],
        "evaluation": evaluation,
        "spec": spec.to_dict(),
    }
    table = DataTable(
        frame,
        name=spec.name or "Custom Design",
        source="Custom DOE",
        metadata={"design": design_payload},
    )
    for factor in factors:
        if factor.name in table.specs:
            table.specs[factor.name].units = factor.units
            table.specs[factor.name].modeling_type = "continuous" if factor.role == "continuous" else "nominal"
    for response in spec.responses:
        if response.name in table.specs:
            table.specs[response.name].modeling_type = "continuous"
            table.specs[response.name].units = response.units
    return table


def _spec_from_table(table: DataTable) -> CustomDesignSpec:
    info = table.metadata.get("design") or {}
    if info.get("design_type") != "Custom":
        raise ValueError("This table has no custom design metadata.")
    payload = info.get("spec")
    if isinstance(payload, dict):
        return CustomDesignSpec.from_dict(payload)
    return CustomDesignSpec(
        factors=[CustomFactor.from_dict(item) for item in info.get("factors", [])],
        responses=[ResponseSpec.from_dict(item) for item in info.get("responses", [])],
        terms=list(info.get("terms", [])),
        criterion=info.get("criterion", "D"),
        runs=info.get("runs", len(table)),
        center_points=info.get("center_points", 0),
        replicate_runs=info.get("replicate_runs", 0),
        block_size=info.get("block_size", 0),
        randomize=info.get("randomize", True),
        seed=info.get("seed", 42),
        starts=info.get("starts", 20),
        constraints=[LinearConstraint.from_dict(item) for item in info.get("constraints", [])],
        name=table.name,
    )


def _table_rows(table: DataTable, spec: CustomDesignSpec) -> tuple[list[dict[str, Any]], list[int]]:
    frame = table.data
    rows: list[dict[str, Any]] = []
    indices: list[int] = []
    for index, record in enumerate(frame.to_dicts()):
        row: dict[str, Any] = {}
        valid = True
        for factor in spec.factors:
            if factor.role == "blocking":
                continue
            value = record.get(factor.name)
            if dtypes.is_missing(value):
                valid = False
                break
            row[factor.name] = float(value) if factor.role == "continuous" else str(value)
        if valid:
            rows.append(row)
            indices.append(index)
    if not rows:
        raise ValueError("No complete design rows.")
    return rows, indices


def _table_block_values(table: DataTable, spec: CustomDesignSpec) -> tuple[str | None, list[str], list[str]]:
    info = table.metadata.get("design") or {}
    block_name = info.get("block_name")
    if not block_name or block_name not in table.columns:
        return None, [], []
    levels = list(info.get("block_levels") or [])
    values = [
        "" if dtypes.is_missing(value) else str(value)
        for value in table.data[block_name].to_list()
    ]
    if not levels:
        levels = list(dict.fromkeys(values))
    return str(block_name), levels, values


def evaluate_custom_design(table: DataTable) -> dict[str, Any]:
    spec = _spec_from_table(table)
    terms = normalize_terms(spec.factors, spec.terms)
    rows, row_indices = _table_rows(table, spec)
    block_name, block_levels, block_values = _table_block_values(table, spec)
    aligned_blocks = (
        [block_values[index] for index in row_indices]
        if block_name and block_values
        else None
    )
    candidates = _candidate_rows(spec, np.random.default_rng(spec.seed + 1), MOMENT_LEVELS)
    return _evaluate_rows(
        rows,
        spec.factors,
        terms,
        spec.criterion,
        candidates,
        block_values=aligned_blocks,
        block_name=block_name,
        block_levels=block_levels,
    )


def _evaluation_frame(evaluation: dict[str, Any]) -> pl.DataFrame:
    return _metric_frame(
        [
            ("Design", "Custom"),
            ("Criterion", evaluation["criterion"]),
            ("Runs", evaluation["runs"]),
            ("Treatment model columns", evaluation.get("treatment_columns", evaluation["model_columns"])),
            ("Design matrix columns", evaluation.get("design_columns", evaluation["model_columns"])),
            ("Rank", evaluation["rank"]),
            ("D-efficiency (%)", evaluation["d_efficiency"]),
            ("A-criterion (trace)", evaluation["a_criterion"]),
            ("I-criterion (avg prediction variance)", evaluation["i_criterion"]),
            ("Max |correlation|", evaluation["max_correlation"]),
            ("Condition number", evaluation["condition_number"]),
        ]
    )


def design_diagnostics(table: DataTable) -> AnalysisResult:
    evaluation = evaluate_custom_design(table)
    spec = _spec_from_table(table)
    terms = normalize_terms(spec.factors, spec.terms)
    rows, row_indices = _table_rows(table, spec)
    block_name, block_levels, block_values = _table_block_values(table, spec)
    aligned_blocks = (
        [block_values[index] for index in row_indices]
        if block_name and block_values
        else None
    )
    matrix, labels = _model_matrix(
        rows,
        spec.factors,
        terms,
        block_values=aligned_blocks,
        block_name=block_name,
        block_levels=block_levels,
    )
    result = AnalysisResult(
        title="Custom Design Evaluation",
        analysis_type="doe_diagnostics",
        params={"design_type": "Custom", "criterion": spec.criterion},
        source_table=table.name,
    )
    result.add_table("Design Summary", _evaluation_frame(evaluation))
    coefficient_matrix = pl.DataFrame(
        {label: matrix[:, index] for index, label in enumerate(labels)}
    )
    if matrix.shape[1] >= 2:
        correlation = _abs_correlation(matrix)
    else:
        correlation = np.ones((matrix.shape[1], matrix.shape[1]))
    np.fill_diagonal(correlation, 0.0)
    correlation_frame = pl.DataFrame(
        {
            "Term": labels,
            **{
                label: correlation[:, index]
                for index, label in enumerate(labels)
            },
        }
    )
    matrix_dict = {
        labels[row_index]: {
            labels[column_index]: float(correlation[row_index, column_index])
            for column_index in range(len(labels))
        }
        for row_index in range(len(labels))
    }
    result.add_table("Term Correlation", correlation_frame)
    result.add_plot(
        "correlation_heatmap",
        {"columns": labels, "matrix": matrix_dict},
        title="Term Correlation",
        data=coefficient_matrix,
    )
    result.summary = (
        f"Custom {spec.criterion}-optimal design with {evaluation['runs']} runs, "
        f"D-efficiency {evaluation['d_efficiency']:.2f}%, max |correlation| {evaluation['max_correlation']:.3f}."
    )
    return result


def _lack_of_fit(
    data: pl.DataFrame,
    factors: Sequence[CustomFactor],
    response: str,
    model,
    block_name: str | None,
) -> pl.DataFrame | None:
    columns = [factor.name for factor in factors if factor.role != "blocking" and factor.name in data.columns]
    if block_name and block_name in data.columns:
        columns.append(block_name)
    if not columns:
        return None
    groups = data.group_by(columns).agg(
        pl.col(response).count().alias("__n__"),
        ((pl.col(response) - pl.col(response).mean()) ** 2).sum().alias("__sse__"),
    )
    sizes = groups["__n__"].to_list()
    pure_df = int(sum(max(0, int(size) - 1) for size in sizes))
    if pure_df <= 0:
        return None
    pure_sse = float(groups["__sse__"].sum())
    lack_df = int(model.df_resid - pure_df)
    if lack_df <= 0:
        return None
    lack_sse = max(0.0, float(model.ssr) - pure_sse)
    ms_lack = lack_sse / lack_df
    ms_pure = pure_sse / pure_df
    f_value = ms_lack / ms_pure if ms_pure else np.nan
    p_value = float(_scipy_stats.f.sf(f_value, lack_df, pure_df)) if np.isfinite(f_value) else np.nan
    return pl.DataFrame(
        [
            {"Source": "Lack of Fit", "SS": lack_sse, "DF": lack_df, "MS": ms_lack, "F": f_value, "p-value": p_value},
            {"Source": "Pure Error", "SS": pure_sse, "DF": pure_df, "MS": ms_pure, "F": np.nan, "p-value": np.nan},
        ]
    )


def _custom_anova(data: pl.DataFrame, response: str, matrix: np.ndarray, labels: Sequence[str]) -> pl.DataFrame | None:
    if matrix.shape[1] <= 1:
        return None
    safe = [f"x{index}" for index in range(1, matrix.shape[1])]
    frame = pl.DataFrame({name: matrix[:, index] for index, name in enumerate(safe, start=1)})
    frame = frame.with_columns(
        pl.Series("__response__", data[response].cast(pl.Float64, strict=False).to_numpy())
    )
    formula = "__response__ ~ " + " + ".join(safe)
    try:
        model = smf.ols(formula, data=frame.to_pandas()).fit()
        table = anova_lm(model, typ=2).reset_index().rename(columns={"index": "Source"})
    except Exception:
        return None
    mapping = dict(zip(safe, labels[1:]))
    result = pl.from_pandas(table)
    return result.with_columns(
        pl.col("Source")
        .map_elements(
            lambda value: display_formula(mapping.get(str(value), str(value))),
            return_dtype=pl.Utf8,
        )
        .alias("Source")
    )


def _profiler_goal(response_spec: ResponseSpec | None) -> ProfilerGoal | None:
    if response_spec is None:
        return None
    goals = {
        "Maximize": "maximize",
        "Minimize": "minimize",
        "Match Target": "target",
        "None": "maximize",
    }
    return ProfilerGoal(
        goals.get(response_spec.goal, "maximize"),
        response_spec.lower,
        response_spec.upper,
        response_spec.target,
    )


def _profiler_session(
    model,
    factors: Sequence[CustomFactor],
    terms: Sequence[str],
    *,
    block_name: str | None,
    block_levels: Sequence[str],
    response: str,
    points: int = 9,
    response_spec: ResponseSpec | None = None,
) -> ProfilerSession:
    profiler_factors: list[ProfilerFactor] = []
    for factor in factors:
        if factor.role == "continuous":
            profiler_factors.append(
                ProfilerFactor(
                    factor.name,
                    "continuous",
                    low=factor.low,
                    high=factor.high,
                    current=factor.center,
                    initial=factor.center,
                    units=factor.units,
                )
            )
        elif factor.role == "categorical" and factor.levels:
            profiler_factors.append(
                ProfilerFactor(
                    factor.name,
                    "categorical",
                    levels=list(factor.levels),
                    current=factor.levels[0],
                    initial=factor.levels[0],
                    units=factor.units,
                )
            )

    def predict(settings: dict[str, Any]) -> float:
        row: dict[str, Any] = {}
        for item in factors:
            if item.role == "continuous":
                row[item.name] = float(settings.get(item.name, item.center))
            elif item.role == "categorical":
                row[item.name] = str(settings.get(item.name, item.levels[0] if item.levels else ""))
        block_values = [block_levels[0]] if block_name and block_levels else None
        matrix, _ = _model_matrix(
            [row],
            factors,
            terms,
            block_values=block_values,
            block_name=block_name,
            block_levels=block_levels,
        )
        return float(model.predict(matrix)[0])

    return ProfilerSession(
        response=response,
        factors=profiler_factors,
        predict=predict,
        response_label=response,
        points=points,
        response_goal=_profiler_goal(response_spec),
    )


def _profiler_frame(
    model,
    factors: Sequence[CustomFactor],
    terms: Sequence[str],
    *,
    block_name: str | None,
    block_levels: Sequence[str],
    points: int = 9,
) -> pl.DataFrame:
    def base_row() -> dict[str, Any]:
        row: dict[str, Any] = {}
        for item in factors:
            if item.role == "continuous":
                row[item.name] = item.center
            elif item.role == "categorical":
                row[item.name] = item.levels[0] if item.levels else ""
        return row

    def predict(row: dict[str, Any]) -> float:
        block_values = [block_levels[0]] if block_name and block_levels else None
        matrix, _ = _model_matrix(
            [row],
            factors,
            terms,
            block_values=block_values,
            block_name=block_name,
            block_levels=block_levels,
        )
        return float(model.predict(matrix)[0])

    rows: list[dict[str, Any]] = []
    for factor in factors:
        if factor.role == "continuous":
            for value in np.linspace(-1.0, 1.0, max(3, points)):
                row = base_row()
                actual = factor.actual(float(value))
                row[factor.name] = actual
                rows.append(
                    {
                        "Factor": factor.name,
                        "Level": actual,
                        "Coded": float(value),
                        "Level Label": f"{actual:.6g}",
                        "Categorical": False,
                        "Predicted": predict(row),
                    }
                )
        elif factor.role == "categorical":
            for index, level in enumerate(factor.levels):
                row = base_row()
                row[factor.name] = level
                rows.append(
                    {
                        "Factor": factor.name,
                        "Level": float(index),
                        "Coded": np.nan,
                        "Level Label": level,
                        "Categorical": True,
                        "Predicted": predict(row),
                    }
                )
    return pl.DataFrame(rows)


def _fit_custom_model(
    table: DataTable,
    response: str,
    terms: Sequence[str] | None = None,
):
    spec = _spec_from_table(table)
    model_terms = normalize_terms(spec.factors, terms or spec.terms)
    frame = table.analysis_df()
    if response not in frame.columns:
        raise KeyError(response)
    block_name, block_levels, _ = _table_block_values(table, spec)
    required = [factor.name for factor in spec.factors if factor.role != "blocking"] + [response]
    if block_name and block_name in frame.columns:
        required.append(block_name)
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise KeyError(f"Missing columns: {', '.join(missing)}")
    data = frame.select(list(dict.fromkeys(required)))
    casts = []
    for factor in spec.factors:
        if factor.role == "continuous" and factor.name in data.columns:
            casts.append(pl.col(factor.name).cast(pl.Float64, strict=False))
        elif factor.role == "categorical" and factor.name in data.columns:
            casts.append(pl.col(factor.name).cast(pl.Utf8))
    casts.append(pl.col(response).cast(pl.Float64, strict=False))
    data = data.with_columns(casts).drop_nulls().drop_nans()
    if data.height < 2:
        raise ValueError("Enter at least two response values before fitting the design model.")
    rows = data.to_dicts()
    block_values = data[block_name].cast(pl.Utf8).to_list() if block_name else None
    matrix, labels = _model_matrix(
        rows,
        spec.factors,
        model_terms,
        block_values=block_values if block_name else None,
        block_name=block_name,
        block_levels=block_levels,
    )
    if matrix.shape[0] <= matrix.shape[1]:
        raise ValueError("Not enough response rows to fit the custom design model.")
    model = sm.OLS(data[response].to_numpy(), matrix).fit()
    return spec, model_terms, data, matrix, labels, model, block_name, block_levels, block_values


def analyze_custom_design(
    table: DataTable,
    response: str,
    terms: Sequence[str] | None = None,
) -> AnalysisResult:
    spec, model_terms, data, matrix, labels, model, block_name, block_levels, block_values = _fit_custom_model(
        table,
        response,
        terms,
    )
    y = data[response]
    pvalues = np.asarray(model.pvalues)
    coefficients = pl.DataFrame(
        {
            "Term": [display_formula(name) for name in labels],
            "Estimate": np.asarray(model.params),
            "Std Error": np.asarray(model.bse),
            "t": np.asarray(model.tvalues),
            "p-value": pvalues,
            "Significance": [p_stars(value) for value in pvalues],
        }
    )
    effects = (
        coefficients.filter(pl.col("Term") != "Intercept")
        .with_columns(pl.col("t").abs().alias("Abs t"))
        .sort("Abs t", descending=True)
    )
    evaluation = evaluate_custom_design(table)
    result = AnalysisResult(
        title=f"Custom DOE Analysis: {response}",
        analysis_type="custom_doe_analysis",
        params={"response": response, "terms": model_terms},
        source_table=table.name,
    )
    result.add_table("Model Coefficients", coefficients)
    result.add_table("Effects (sorted by |t|)", effects)
    result.add_table(
        "Model Metrics",
        _metric_frame(
            [
                ("Design", "Custom"),
                ("Criterion", spec.criterion),
                ("Response", response),
                ("Runs used", data.height),
                ("Model terms", len(model_terms)),
                ("R-squared", model.rsquared),
                ("Adjusted R-squared", model.rsquared_adj),
                ("F statistic", model.fvalue),
                ("Model p-value", model.f_pvalue),
                ("RMSE", float(np.sqrt(model.mse_resid))),
                ("AIC", model.aic),
                ("BIC", model.bic),
            ]
        ),
    )
    result.add_table("Design Evaluation", _evaluation_frame(evaluation))
    anova = _custom_anova(data, response, matrix, labels)
    if anova is not None:
        result.add_table("ANOVA", anova)
    lack_of_fit = _lack_of_fit(data, spec.factors, response, model, block_name)
    if lack_of_fit is not None:
        result.add_table("Lack of Fit", lack_of_fit)
    fittedvalues = np.asarray(model.fittedvalues)
    residuals = np.asarray(model.resid)
    prediction = pl.DataFrame(
        {"Actual": y.to_numpy(), "Predicted": fittedvalues, "Residual": residuals}
    )
    result.add_plot("doe_pareto", {}, title="Pareto Plot of Standardized Effects", data=effects)
    result.add_plot(
        "actual_predicted",
        {"actual": "Actual", "predicted": "Predicted"},
        title="Actual vs Predicted",
        data=prediction,
    )
    result.add_plot(
        "residual_fitted",
        {"fitted": "Predicted", "residual": "Residual"},
        title="Residuals vs Fitted",
        data=prediction,
    )
    profiler = _profiler_frame(
        model,
        spec.factors,
        model_terms,
        block_name=block_name,
        block_levels=block_levels,
    )
    if not profiler.is_empty():
        result.add_table("Prediction Profiler", profiler)
        result.add_plot(
            "profiler",
            {
                "factor": "Factor",
                "level": "Level",
                "label": "Level Label",
                "categorical": "Categorical",
                "predicted": "Predicted",
                "x_label": "Actual Level",
            },
            title="Prediction Profiler",
            data=profiler,
        )
    result.add_model("custom_design_model", model)
    result.add_model("custom_design_spec", spec)
    response_spec = next((item for item in spec.responses if item.name == response), None)
    try:
        result.profiler_session = _profiler_session(
            model,
            spec.factors,
            model_terms,
            block_name=block_name,
            block_levels=block_levels,
            response=response,
            response_spec=response_spec,
        )
    except Exception:
        result.profiler_session = None
    result.summary = (
        f"{model.rsquared:.4f} R-squared, adjusted R² = {model.rsquared_adj:.4f}, "
        f"model p = {model.f_pvalue:.4g}, N = {data.height}. "
        f"Design D-efficiency {evaluation['d_efficiency']:.2f}%."
    )
    return result


def prediction_profiler(
    table: DataTable,
    response: str,
    order: int = 2,
    points: int = 9,
) -> AnalysisResult:
    del order
    spec, model_terms, data, matrix, labels, model, block_name, block_levels, block_values = _fit_custom_model(
        table,
        response,
    )
    profiler = _profiler_frame(
        model,
        spec.factors,
        model_terms,
        block_name=block_name,
        block_levels=block_levels,
        points=points,
    )
    result = AnalysisResult(
        title=f"Prediction Profiler: {response}",
        analysis_type="custom_prediction_profiler",
        params={"response": response, "points": points},
        source_table=table.name,
    )
    result.add_table("Prediction Profiler", profiler)
    result.add_plot(
        "profiler",
        {
            "factor": "Factor",
            "level": "Level",
            "label": "Level Label",
            "categorical": "Categorical",
            "predicted": "Predicted",
            "x_label": "Actual Level",
        },
        title="Prediction Profiler",
        data=profiler,
    )
    result.add_model("custom_design_model", model)
    response_spec = next((item for item in spec.responses if item.name == response), None)
    try:
        result.profiler_session = _profiler_session(
            model,
            spec.factors,
            model_terms,
            block_name=block_name,
            block_levels=block_levels,
            response=response,
            points=points,
            response_spec=response_spec,
        )
    except Exception:
        result.profiler_session = None
    result.summary = (
        f"Prediction profiler for {response} across {len(spec.factors)} factor(s), "
        "holding other factors at their center or first categorical level."
    )
    return result


def simulate_response(
    table: DataTable,
    response: str,
    order: int = 2,
    simulations: int = 1000,
    noise_sd: float | None = None,
    distribution: str = "normal",
    lsl: float | None = None,
    usl: float | None = None,
    seed: int = 42,
) -> AnalysisResult:
    del order
    if simulations < 10:
        raise ValueError("At least ten simulated runs are required.")
    spec, model_terms, data, matrix, labels, model, block_name, block_levels, block_values = _fit_custom_model(
        table,
        response,
    )
    rng = np.random.default_rng(seed)
    settings: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = max(1000, simulations * 200)
    while len(settings) < simulations and attempts < max_attempts:
        attempts += 1
        row: dict[str, Any] = {}
        for factor in spec.factors:
            if factor.role == "continuous":
                row[factor.name] = float(rng.uniform(factor.low, factor.high))
            elif factor.role == "categorical":
                row[factor.name] = str(rng.choice(factor.levels))
        if _constraint_ok(row, spec.constraints):
            settings.append(row)
    if len(settings) < simulations:
        raise ValueError(
            "Could not generate enough simulated runs that satisfy the factor constraints. "
            "Relax the constraints or reduce the number of simulations."
        )
    simulated_blocks = [str(rng.choice(block_levels)) for _ in range(simulations)] if block_name else None
    simulated_matrix, _ = _model_matrix(
        settings,
        spec.factors,
        model_terms,
        block_values=simulated_blocks,
        block_name=block_name,
        block_levels=block_levels,
    )
    systematic = np.asarray(model.predict(simulated_matrix), dtype=float)
    sd = float(noise_sd if noise_sd is not None else np.sqrt(max(model.mse_resid, 0.0)))
    distribution = distribution.lower()
    if distribution in {"normal", "gaussian"}:
        noise = rng.normal(0.0, sd, simulations) if sd > 0 else np.zeros(simulations)
    elif distribution in {"lognormal", "lognormal_noise"}:
        if sd > 0:
            sigma_log = math.sqrt(math.log1p(sd ** 2))
            noise = rng.lognormal(mean=-0.5 * sigma_log ** 2, sigma=sigma_log, size=simulations) - 1.0
        else:
            noise = np.zeros(simulations)
    elif distribution in {"uniform", "uniform_noise"}:
        half = sd * np.sqrt(3)
        noise = rng.uniform(-half, half, simulations)
    else:
        noise = rng.normal(0.0, sd, simulations) if sd > 0 else np.zeros(simulations)
    simulated = systematic + noise
    frame = pl.DataFrame(settings)
    if block_name:
        frame = frame.with_columns(pl.Series(block_name, simulated_blocks))
    frame = frame.with_columns(
        pl.Series("Systematic", systematic),
        pl.Series("Noise", noise),
        pl.Series("Simulated", simulated),
    )
    if lsl is not None and usl is not None:
        frame = frame.with_columns(
            ((pl.col("Simulated") >= lsl) & (pl.col("Simulated") <= usl)).alias("Within Spec")
        )
        yield_rate = float(frame["Within Spec"].cast(pl.Float64).mean())
    else:
        yield_rate = np.nan
    result = AnalysisResult(
        title=f"Response Simulation: {response}",
        analysis_type="custom_response_simulation",
        params={
            "response": response,
            "simulations": simulations,
            "noise_sd": noise_sd,
            "distribution": distribution,
            "lsl": lsl,
            "usl": usl,
            "seed": seed,
        },
        source_table=table.name,
    )
    result.add_table(
        "Simulation Summary",
        pl.DataFrame(
            [
                {
                    "Simulations": simulations,
                    "Noise Std Dev": sd,
                    "Noise Distribution": distribution,
                    "Mean": float(np.mean(simulated)),
                    "Std Dev": float(np.std(simulated, ddof=1)),
                    "P05": float(np.quantile(simulated, 0.05)),
                    "P50": float(np.quantile(simulated, 0.50)),
                    "P95": float(np.quantile(simulated, 0.95)),
                    "Within Spec": yield_rate,
                    "Expected PPM": (1 - yield_rate) * 1e6 if np.isfinite(yield_rate) else np.nan,
                }
            ]
        ),
    )
    result.add_table("Simulated Runs (first 200)", frame.head(200), include_in_report=False)
    result.add_plot("histogram", {"column": "Simulated", "lsl": lsl, "usl": usl}, title=f"Simulated {response}", data=frame)
    if lsl is not None or usl is not None:
        result.add_plot("capability", {"column": "Simulated", "lsl": lsl, "usl": usl}, title=f"Simulated Capability: {response}", data=frame)
    result.add_model("custom_design_model", model)
    result.summary = (
        f"{simulations} simulations from the fitted custom model; mean {np.mean(simulated):.6g}, "
        f"std dev {np.std(simulated, ddof=1):.6g}"
        + (f", within-spec {yield_rate:.2%}." if np.isfinite(yield_rate) else ".")
    )
    return result
