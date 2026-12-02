"""Replay validated SQL and Python execution units behind one narrow API.

The adapters replay individual execution units. SQL units contain executable
SQL. Python-trace units represent calls at boundaries controlled by LogicDB and
dispatch through an injected runner.
"""

from __future__ import annotations

import base64
import hashlib
import inspect
import json
import math
import re
import statistics
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from datetime import time as datetime_time
from decimal import Decimal
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Mapping,
    Optional,
    Protocol,
    Tuple,
    Union,
)

RouteContext = Any
DigestFunction = Callable[[Any], str]


class ExecutionAdapterError(RuntimeError):
    """Base error raised by execution-unit replay."""


class UnknownExecutionUnit(ExecutionAdapterError, KeyError):
    """Raised when replay requests an unregistered execution-unit ID."""


class UnsupportedExecutionBoundary(ExecutionAdapterError, ValueError):
    """Raised when a Python trace leaves LogicDB's controlled boundaries."""


class ExecutionUnitFailed(ExecutionAdapterError):
    """Wrap a runner failure with the responsible execution-unit ID."""

    def __init__(self, unit_id: str, boundary: str, cause: BaseException) -> None:
        super().__init__(
            f"execution unit {unit_id!r} failed at boundary {boundary!r}: {cause}"
        )
        self.unit_id = unit_id
        self.boundary = boundary
        self.cause = cause


@dataclass(frozen=True)
class SQLExecutionUnit:
    """One replayable SQL statement with optional positional parameters."""

    unit_id: str
    sql: str
    parameters: Tuple[Any, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    order_sensitive: Optional[bool] = None

    def __post_init__(self) -> None:
        if not str(self.unit_id).strip():
            raise ValueError("SQL execution-unit ID must be non-empty")
        if not str(self.sql).strip():
            raise ValueError(f"SQL execution unit {self.unit_id!r} has empty SQL")
        object.__setattr__(self, "parameters", tuple(self.parameters))
        object.__setattr__(self, "metadata", dict(self.metadata))
        order_sensitive = self.order_sensitive
        if order_sensitive is None:
            order_sensitive = bool(
                re.search(r"\border\s+by\b", self.sql, re.IGNORECASE)
                or self.metadata.get("order_sensitive", False)
                or self.metadata.get("result_order") in {"ordered", "ranked", "top_k"}
            )
        object.__setattr__(self, "order_sensitive", bool(order_sensitive))


CONTROLLED_PYTHON_BOUNDARIES = frozenset(
    {"execute", "read_relation", "select_relation", "execute_python"}
)


@dataclass(frozen=True)
class PythonTraceUnit:
    """One observed call at a LogicDB-controlled Python execution boundary."""

    unit_id: str
    boundary: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        unit_id = str(self.unit_id).strip()
        boundary = str(self.boundary).strip()
        if not unit_id:
            raise ValueError("Python trace execution-unit ID must be non-empty")
        if boundary not in CONTROLLED_PYTHON_BOUNDARIES:
            allowed = ", ".join(sorted(CONTROLLED_PYTHON_BOUNDARIES))
            raise UnsupportedExecutionBoundary(
                f"boundary {boundary!r} is not replayable; allowed boundaries: {allowed}"
            )
        object.__setattr__(self, "unit_id", unit_id)
        object.__setattr__(self, "boundary", boundary)
        object.__setattr__(self, "arguments", dict(self.arguments))
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True)
class TabularResult:
    """A relational result whose rows have bag semantics."""

    columns: Tuple[str, ...]
    rows: Tuple[Tuple[Any, ...], ...]


@dataclass(frozen=True)
class ExecutionOutput:
    """Runner output with an explicit semantic value for digesting.

    ``details`` may contain timing, logs, cache statistics, or other
    non-deterministic diagnostics.  Only ``value`` contributes to the digest.
    """

    value: Any
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class UnitMeasurement:
    """Measured replay outcome for one execution unit."""

    unit_id: str
    boundary: str
    elapsed_ms: float
    digest: str
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReplayMeasurement:
    """Ordered outcomes from one replay invocation."""

    units: Tuple[UnitMeasurement, ...]

    @property
    def total_ms(self) -> float:
        return sum(unit.elapsed_ms for unit in self.units)

    @property
    def digests(self) -> Dict[str, str]:
        return {unit.unit_id: unit.digest for unit in self.units}


@dataclass(frozen=True)
class UnitValidation:
    """Digest comparison for one replayed execution unit."""

    unit_id: str
    reference_digest: str
    observed_digest: str

    @property
    def valid(self) -> bool:
        return self.reference_digest == self.observed_digest


@dataclass(frozen=True)
class ValidationResult:
    """Measured replay plus exact digest comparisons."""

    measurement: ReplayMeasurement
    units: Tuple[UnitValidation, ...]

    @property
    def valid(self) -> bool:
        return all(unit.valid for unit in self.units)

    @property
    def mismatched_unit_ids(self) -> Tuple[str, ...]:
        return tuple(unit.unit_id for unit in self.units if not unit.valid)


@dataclass(frozen=True)
class PairedReplayOutcome:
    """Alternating baseline/candidate measurement for one execution unit."""

    unit_id: str
    baseline_ms: float
    staged_ms: float
    result_equal: bool
    repetitions: int
    baseline_samples_ms: Tuple[float, ...] = ()
    staged_samples_ms: Tuple[float, ...] = ()

    @property
    def paired_changes_ms(self) -> Tuple[float, ...]:
        """Candidate-minus-baseline changes from paired replay repetitions."""

        return tuple(
            float(staged) - float(baseline)
            for baseline, staged in zip(
                self.baseline_samples_ms, self.staged_samples_ms
            )
        )

    @property
    def paired_change_ms(self) -> float:
        changes = self.paired_changes_ms
        if changes:
            return float(statistics.median(changes))
        return float(self.staged_ms) - float(self.baseline_ms)

    @property
    def saving_ms(self) -> float:
        return -self.paired_change_ms

    @property
    def timing_envelope_ms(self) -> float:
        """Baseline-only allowance for normal replay variation."""

        samples = tuple(float(value) for value in self.baseline_samples_ms)
        if len(samples) < 2:
            return 0.0
        return max(samples) - min(samples)

    @property
    def regression_ms(self) -> float:
        return max(0.0, self.paired_change_ms)

    @property
    def within_timing_envelope(self) -> bool:
        return self.regression_ms <= self.timing_envelope_ms


class SQLRunner(Protocol):
    def __call__(
        self, unit: SQLExecutionUnit, route: RouteContext
    ) -> Union[Any, ExecutionOutput]:
        """Execute one SQL unit under an opaque route/configuration."""


class PythonBoundaryRunner(Protocol):
    def __call__(
        self,
        boundary: str,
        arguments: Mapping[str, Any],
        route: RouteContext,
    ) -> Union[Any, ExecutionOutput]:
        """Execute one controlled trace boundary under a route/configuration."""


def _canonical_value(value: Any) -> Any:
    """Convert common result values into a deterministic JSON value."""

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return {"__float__": "nan"}
        if math.isinf(value):
            return {"__float__": "inf" if value > 0 else "-inf"}
        return {"__float__": value.hex()}
    if isinstance(value, Decimal):
        return {"__decimal__": str(value)}
    if isinstance(value, (datetime, date, datetime_time)):
        return {
            "__temporal__": type(value).__name__,
            "value": value.isoformat(),
        }
    if isinstance(value, bytes):
        return {"__bytes__": base64.b64encode(value).decode("ascii")}
    if isinstance(value, Mapping):
        entries = [
            (_canonical_value(key), _canonical_value(child))
            for key, child in value.items()
        ]
        entries.sort(key=lambda pair: _canonical_json(pair[0]))
        return {"__mapping__": entries}
    if isinstance(value, (set, frozenset)):
        items = [_canonical_value(item) for item in value]
        items.sort(key=_canonical_json)
        return {"__set__": items}
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    if hasattr(value, "tolist") and callable(value.tolist):
        return {
            "__array__": _canonical_value(value.tolist()),
            "dtype": str(getattr(value, "dtype", "")),
        }
    return {
        "__object__": f"{type(value).__module__}.{type(value).__qualname__}",
        "value": str(value),
    }


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    )


def stable_digest(value: Any, *, order_sensitive: bool = False) -> str:
    """Return a process-stable SHA-256 digest for a semantic result value.

    Relational rows are canonicalized as a bag, matching LogicDB's existing
    result-validation semantics.  Other sequences retain their order.
    """

    if isinstance(value, TabularResult):
        rows = [_canonical_value(row) for row in value.rows]
        if not order_sensitive:
            rows.sort(key=_canonical_json)
        canonical = {
            "__tabular__": {
                "columns": [_canonical_value(column) for column in value.columns],
                "rows": rows,
            }
        }
    else:
        canonical = _canonical_value(value)
    return hashlib.sha256(_canonical_json(canonical).encode("utf-8")).hexdigest()


def _normalize_unit_ids(unit_ids: Iterable[str]) -> Tuple[str, ...]:
    normalized = tuple(str(unit_id) for unit_id in unit_ids)
    if len(set(normalized)) != len(normalized):
        raise ValueError("unit_ids must not contain duplicates")
    return normalized


def _route_context(
    route: RouteContext, configuration: RouteContext
) -> RouteContext:
    if route is not None and configuration is not None:
        raise ValueError("provide route or configuration, not both")
    return configuration if configuration is not None else route


def _measurement_output(raw: Any) -> Tuple[Any, Mapping[str, Any]]:
    if isinstance(raw, ExecutionOutput):
        return raw.value, dict(raw.details)
    return raw, {}


class _ExecutionAdapter:
    def __init__(self, digest_fn: DigestFunction = stable_digest) -> None:
        self._digest_fn = digest_fn

    def measure(
        self,
        unit_ids: Iterable[str],
        route: RouteContext = None,
        *,
        configuration: RouteContext = None,
    ) -> ReplayMeasurement:
        context = _route_context(route, configuration)
        requested = _normalize_unit_ids(unit_ids)
        measurements = tuple(self._measure_one(unit_id, context) for unit_id in requested)
        return ReplayMeasurement(measurements)

    def validate(
        self,
        unit_ids: Iterable[str],
        reference_digests: Mapping[str, str],
        route: RouteContext = None,
        *,
        configuration: RouteContext = None,
    ) -> ValidationResult:
        requested = _normalize_unit_ids(unit_ids)
        missing = [unit_id for unit_id in requested if unit_id not in reference_digests]
        if missing:
            raise ValueError(
                "missing reference digest for execution units: " + ", ".join(missing)
            )
        measurement = self.measure(
            requested,
            route,
            configuration=configuration,
        )
        comparisons = tuple(
            UnitValidation(
                unit_id=unit.unit_id,
                reference_digest=str(reference_digests[unit.unit_id]),
                observed_digest=unit.digest,
            )
            for unit in measurement.units
        )
        return ValidationResult(measurement=measurement, units=comparisons)

    def _measure_one(
        self, unit_id: str, context: RouteContext
    ) -> UnitMeasurement:  # pragma: no cover - abstract dispatch.
        raise NotImplementedError


class SQLExecutionAdapter(_ExecutionAdapter):
    """Replay SQL units through a DB-API connection or an injected runner.

    A custom runner receives ``(unit, route_or_configuration)``.  With a
    connection, the optional resolver may rewrite a unit for the supplied
    route, and the optional connection provider may select a route-private
    connection.  The adapter owns neither supplied nor provider connections.
    """

    def __init__(
        self,
        units: Union[
            Mapping[str, Union[SQLExecutionUnit, str, Mapping[str, Any]]],
            Iterable[SQLExecutionUnit],
        ],
        *,
        connection: Any = None,
        connection_provider: Optional[Callable[[RouteContext], Any]] = None,
        runner: Optional[SQLRunner] = None,
        sql_resolver: Optional[
            Callable[[SQLExecutionUnit, RouteContext], Union[str, SQLExecutionUnit]]
        ] = None,
        digest_fn: DigestFunction = stable_digest,
    ) -> None:
        super().__init__(digest_fn)
        configured = sum(
            value is not None for value in (connection, connection_provider, runner)
        )
        if configured != 1:
            raise ValueError(
                "configure exactly one of connection, connection_provider, or runner"
            )
        self._units = self._coerce_units(units)
        self._connection = connection
        self._connection_provider = connection_provider
        self._runner = runner
        self._sql_resolver = sql_resolver

    @staticmethod
    def _coerce_units(
        units: Union[
            Mapping[str, Union[SQLExecutionUnit, str, Mapping[str, Any]]],
            Iterable[SQLExecutionUnit],
        ]
    ) -> Dict[str, SQLExecutionUnit]:
        result: Dict[str, SQLExecutionUnit] = {}
        source = units.items() if isinstance(units, Mapping) else (
            (unit.unit_id, unit) for unit in units
        )
        for key, value in source:
            unit_id = str(key)
            if isinstance(value, SQLExecutionUnit):
                unit = value
                if unit.unit_id != unit_id:
                    raise ValueError(
                        f"SQL unit key {unit_id!r} does not match {unit.unit_id!r}"
                    )
            elif isinstance(value, str):
                unit = SQLExecutionUnit(unit_id=unit_id, sql=value)
            elif isinstance(value, Mapping):
                unit = SQLExecutionUnit(
                    unit_id=unit_id,
                    sql=str(value.get("sql", "")),
                    parameters=tuple(value.get("parameters", ())),
                    metadata=dict(value.get("metadata", {})),
                    order_sensitive=value.get("order_sensitive"),
                )
            else:
                raise TypeError(f"unsupported SQL execution unit: {type(value)!r}")
            if unit_id in result:
                raise ValueError(f"duplicate SQL execution-unit ID {unit_id!r}")
            result[unit_id] = unit
        return result

    def _get_unit(self, unit_id: str) -> SQLExecutionUnit:
        try:
            return self._units[unit_id]
        except KeyError as error:
            raise UnknownExecutionUnit(unit_id) from error

    def _execute_default(
        self, unit: SQLExecutionUnit, context: RouteContext
    ) -> ExecutionOutput:
        connection = (
            self._connection_provider(context)
            if self._connection_provider is not None
            else self._connection
        )
        if connection is None:
            raise RuntimeError("connection provider returned no connection")
        resolved: Union[str, SQLExecutionUnit] = unit
        if self._sql_resolver is not None:
            resolved = self._sql_resolver(unit, context)
        if isinstance(resolved, SQLExecutionUnit):
            sql = resolved.sql
            parameters = resolved.parameters
        else:
            sql = str(resolved)
            parameters = unit.parameters
        if not sql.strip():
            raise ValueError(f"SQL resolver returned empty SQL for {unit.unit_id!r}")

        cursor = (
            connection.execute(sql, parameters)
            if parameters
            else connection.execute(sql)
        )
        rows = tuple(tuple(row) for row in cursor.fetchall())
        description = cursor.description or ()
        columns = tuple(str(column[0]) for column in description)
        return ExecutionOutput(
            value=TabularResult(columns=columns, rows=rows),
            details={"row_count": len(rows)},
        )

    def _measure_one(self, unit_id: str, context: RouteContext) -> UnitMeasurement:
        unit = self._get_unit(unit_id)
        started = time.perf_counter_ns()
        try:
            raw = (
                self._runner(unit, context)
                if self._runner is not None
                else self._execute_default(unit, context)
            )
            value, details = _measurement_output(raw)
            digest = (
                stable_digest(value, order_sensitive=bool(unit.order_sensitive))
                if self._digest_fn is stable_digest
                else self._digest_fn(value)
            )
        except Exception as error:
            if isinstance(error, ExecutionAdapterError):
                raise
            raise ExecutionUnitFailed(unit_id, "execute", error) from error
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
        return UnitMeasurement(
            unit_id=unit_id,
            boundary="execute",
            elapsed_ms=elapsed_ms,
            digest=digest,
            details=details,
        )


class PythonTraceExecutionAdapter(_ExecutionAdapter):
    """Replay only observed calls at LogicDB-controlled tool boundaries.

    ``runner`` may be one dispatcher accepting ``(boundary, arguments,
    route_or_configuration)`` or a mapping from each controlled boundary to a
    callable.  Boundary callables may accept ``(arguments, route)`` or just
    ``(arguments)``.  In particular, ``execute_python`` remains delegated to
    the caller's existing sandboxed runner; code evaluation remains with that
    runner.
    """

    def __init__(
        self,
        units: Union[
            Mapping[str, Union[PythonTraceUnit, Mapping[str, Any]]],
            Iterable[PythonTraceUnit],
        ],
        *,
        runner: Union[
            PythonBoundaryRunner,
            Mapping[str, Callable[..., Union[Any, ExecutionOutput]]],
        ],
        digest_fn: DigestFunction = stable_digest,
    ) -> None:
        super().__init__(digest_fn)
        if runner is None:
            raise ValueError("Python trace replay requires an injected runner")
        self._units = self._coerce_units(units)
        self._runner = runner
        if isinstance(runner, Mapping):
            unsupported = set(runner) - CONTROLLED_PYTHON_BOUNDARIES
            if unsupported:
                raise UnsupportedExecutionBoundary(
                    "runner mapping contains unsupported boundaries: "
                    + ", ".join(sorted(unsupported))
                )
            required = {unit.boundary for unit in self._units.values()}
            missing = required - set(runner)
            if missing:
                raise ValueError(
                    "missing runner for controlled boundaries: "
                    + ", ".join(sorted(missing))
                )

    @staticmethod
    def _coerce_units(
        units: Union[
            Mapping[str, Union[PythonTraceUnit, Mapping[str, Any]]],
            Iterable[PythonTraceUnit],
        ]
    ) -> Dict[str, PythonTraceUnit]:
        result: Dict[str, PythonTraceUnit] = {}
        source = units.items() if isinstance(units, Mapping) else (
            (unit.unit_id, unit) for unit in units
        )
        for key, value in source:
            unit_id = str(key)
            if isinstance(value, PythonTraceUnit):
                unit = value
                if unit.unit_id != unit_id:
                    raise ValueError(
                        f"trace unit key {unit_id!r} does not match {unit.unit_id!r}"
                    )
            elif isinstance(value, Mapping):
                unit = PythonTraceUnit(
                    unit_id=unit_id,
                    boundary=str(value.get("boundary", value.get("tool", ""))),
                    arguments=dict(value.get("arguments", value.get("args", {}))),
                    metadata=dict(value.get("metadata", {})),
                )
            else:
                raise TypeError(f"unsupported Python trace unit: {type(value)!r}")
            if unit_id in result:
                raise ValueError(f"duplicate Python trace execution-unit ID {unit_id!r}")
            result[unit_id] = unit
        return result

    def _get_unit(self, unit_id: str) -> PythonTraceUnit:
        try:
            return self._units[unit_id]
        except KeyError as error:
            raise UnknownExecutionUnit(unit_id) from error

    @staticmethod
    def _call_boundary_runner(
        runner: Callable[..., Union[Any, ExecutionOutput]],
        arguments: Mapping[str, Any],
        context: RouteContext,
    ) -> Union[Any, ExecutionOutput]:
        try:
            signature = inspect.signature(runner)
        except (TypeError, ValueError):
            return runner(arguments, context)
        positional = [
            parameter
            for parameter in signature.parameters.values()
            if parameter.kind
            in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
        ]
        accepts_varargs = any(
            parameter.kind == parameter.VAR_POSITIONAL
            for parameter in signature.parameters.values()
        )
        if accepts_varargs or len(positional) >= 2:
            return runner(arguments, context)
        return runner(arguments)

    def _run(
        self, unit: PythonTraceUnit, context: RouteContext
    ) -> Union[Any, ExecutionOutput]:
        if isinstance(self._runner, Mapping):
            boundary_runner = self._runner[unit.boundary]
            return self._call_boundary_runner(
                boundary_runner, unit.arguments, context
            )
        return self._runner(unit.boundary, unit.arguments, context)

    def _measure_one(self, unit_id: str, context: RouteContext) -> UnitMeasurement:
        unit = self._get_unit(unit_id)
        started = time.perf_counter_ns()
        try:
            raw = self._run(unit, context)
            value, details = _measurement_output(raw)
            digest = self._digest_fn(value)
        except Exception as error:
            if isinstance(error, ExecutionAdapterError):
                raise
            raise ExecutionUnitFailed(unit_id, unit.boundary, error) from error
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
        return UnitMeasurement(
            unit_id=unit_id,
            boundary=unit.boundary,
            elapsed_ms=elapsed_ms,
            digest=digest,
            details=details,
        )


class CompositeExecutionAdapter(_ExecutionAdapter):
    """Replay mixed SQL/Python units through explicit unit-level bindings."""

    def __init__(self, bindings: Mapping[str, _ExecutionAdapter]) -> None:
        super().__init__()
        self._bindings = {
            str(unit_id): adapter for unit_id, adapter in bindings.items()
        }
        if not self._bindings:
            raise ValueError("composite execution adapter requires at least one unit")
        if any(
            not isinstance(adapter, _ExecutionAdapter)
            for adapter in self._bindings.values()
        ):
            raise TypeError("every composite binding must be an execution adapter")

    def _measure_one(self, unit_id: str, context: RouteContext) -> UnitMeasurement:
        try:
            adapter = self._bindings[unit_id]
        except KeyError as error:
            raise UnknownExecutionUnit(unit_id) from error
        return adapter.measure([unit_id], route=context).units[0]


def _median(values: Iterable[float]) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def compare_sql_routes(
    unit_ids: Iterable[str],
    sql_by_unit: Mapping[str, str],
    candidate_sql_by_unit: Mapping[str, str],
    *,
    baseline_connection: Any,
    candidate_connection: Any,
    repetitions: int = 3,
) -> Tuple[PairedReplayOutcome, ...]:
    """Replay each SQL unit against baseline and realized target in alternating order."""

    requested = tuple(
        unit_id
        for unit_id in _normalize_unit_ids(unit_ids)
        if str(sql_by_unit.get(unit_id, "")).strip()
    )
    baseline_units = {
        unit_id: SQLExecutionUnit(unit_id=unit_id, sql=sql_by_unit[unit_id])
        for unit_id in requested
    }
    baseline_adapter = SQLExecutionAdapter(
        baseline_units,
        connection=baseline_connection,
    )
    candidate_adapter = SQLExecutionAdapter(
        {
            unit_id: SQLExecutionUnit(
                unit_id=unit_id,
                sql=candidate_sql_by_unit.get(unit_id, sql_by_unit[unit_id]),
                order_sensitive=baseline_units[unit_id].order_sensitive,
            )
            for unit_id in requested
        },
        connection=candidate_connection,
    )
    repeat_count = max(1, int(repetitions))
    outcomes = []
    for unit_id in requested:
        baseline_times = []
        candidate_times = []
        baseline_digests = []
        candidate_digests = []
        for repetition in range(repeat_count):
            order = (
                (baseline_adapter, baseline_times, baseline_digests),
                (candidate_adapter, candidate_times, candidate_digests),
            )
            if repetition % 2:
                order = tuple(reversed(order))
            for adapter, times, digests in order:
                measurement = adapter.measure((unit_id,)).units[0]
                times.append(measurement.elapsed_ms)
                digests.append(measurement.digest)
        outcomes.append(
            PairedReplayOutcome(
                unit_id=unit_id,
                baseline_ms=_median(baseline_times),
                staged_ms=_median(candidate_times),
                result_equal=(
                    len(set(baseline_digests)) == 1
                    and len(set(candidate_digests)) == 1
                    and baseline_digests[0] == candidate_digests[0]
                ),
                repetitions=repeat_count,
                baseline_samples_ms=tuple(baseline_times),
                staged_samples_ms=tuple(candidate_times),
            )
        )
    return tuple(outcomes)


__all__ = [
    "CONTROLLED_PYTHON_BOUNDARIES",
    "CompositeExecutionAdapter",
    "PairedReplayOutcome",
    "ExecutionAdapterError",
    "ExecutionOutput",
    "ExecutionUnitFailed",
    "PythonTraceExecutionAdapter",
    "PythonTraceUnit",
    "ReplayMeasurement",
    "SQLExecutionAdapter",
    "SQLExecutionUnit",
    "TabularResult",
    "UnitMeasurement",
    "UnitValidation",
    "UnknownExecutionUnit",
    "UnsupportedExecutionBoundary",
    "ValidationResult",
    "compare_sql_routes",
    "stable_digest",
]
