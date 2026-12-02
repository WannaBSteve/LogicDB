#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Backend-grounded route-latency estimates for physical-design admission.

The admission gates need one comparable quantity: milliseconds saved by an
action over an execution unit.  DuckDB does not expose a portable total plan
cost or hypothetical-index catalog, so this module prices the operator work
that changes between the current and candidate routes.  Completed request
latencies calibrate the operator model; private realization and replay remain
the authority for publication.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import threading
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np
from scipy.optimize import lsq_linear

_MB = 1024.0 * 1024.0
_MILLION = 1_000_000.0

_COST_UNIT_NAMES = (
    "fixed_ms",
    "sequential_scan_ms_per_mb",
    "index_scan_ms_per_mb",
    "join_ms_per_mrow",
    "aggregate_ms_per_mrow",
    "sort_ms_per_mrow",
    "other_ms_per_mrow",
    "index_lookup_ms",
)


def _finite_nonnegative(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except Exception:
        return float(default)
    if not math.isfinite(parsed) or parsed < 0.0:
        return float(default)
    return parsed


def _estimated_cardinality(extra: Mapping[str, Any]) -> float:
    for key in ("Estimated Cardinality", "estimated_cardinality", "EC", "Rows"):
        if key not in extra:
            continue
        raw = str(extra.get(key, "") or "").replace(",", "").strip()
        match = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", raw)
        if match:
            return _finite_nonnegative(match.group(0))
    return 0.0


def _mentions_identifier(text: str, identifier: str) -> bool:
    ident = str(identifier or "").strip().strip('"`').lower()
    if not ident:
        return False
    return re.search(
        rf"(?:^|[^a-z0-9_])(?:[a-z0-9_]+\.)?{re.escape(ident)}(?:$|[^a-z0-9_])",
        str(text or "").lower(),
    ) is not None


def _sql_text(query: Mapping[str, Any]) -> str:
    arguments = query.get("arguments")
    arguments = arguments if isinstance(arguments, Mapping) else {}
    return str(
        query.get("sql")
        or query.get("query")
        or arguments.get("sql")
        or arguments.get("query")
        or ""
    ).strip()


def _mapping_number(record: Mapping[str, Any], keys: Sequence[str]) -> Optional[float]:
    for key in keys:
        if record.get(key) is None:
            continue
        try:
            value = float(record[key])
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value >= 0.0:
            return value
    return None


def _database_elapsed_ms(record: Mapping[str, Any]) -> Optional[float]:
    direct = _mapping_number(
        record,
        (
            "database_ms",
            "db_ms",
            "db_access_ms",
            "sql_ms",
            "boundary_elapsed_ms",
            "elapsed_ms",
            "latency_ms",
            "execution_ms",
            "runtime_ms",
            "observed_cost_ms",
        ),
    )
    if direct is not None:
        return direct
    seconds = _mapping_number(
        record,
        ("database_seconds", "db_seconds", "elapsed_seconds", "latency_seconds"),
    )
    return None if seconds is None else 1000.0 * seconds


def _database_specific_elapsed_ms(record: Mapping[str, Any]) -> Optional[float]:
    direct = _mapping_number(
        record,
        ("database_ms", "db_ms", "db_access_ms", "sql_ms", "boundary_elapsed_ms"),
    )
    if direct is not None:
        return direct
    seconds = _mapping_number(record, ("database_seconds", "db_seconds"))
    return None if seconds is None else 1000.0 * seconds


def _record_is_program(record: Mapping[str, Any]) -> bool:
    mode = str(record.get("execution_mode") or record.get("mode") or "").lower()
    action = str(record.get("action") or record.get("boundary") or "").lower()
    return bool(
        record.get("code")
        or record.get("python")
        or record.get("python_code")
        or action == "execute_python"
        or mode in {"python", "hybrid", "program"}
    )


def _candidate_field(candidate: Any, name: str, default: Any = None) -> Any:
    if isinstance(candidate, Mapping):
        return candidate.get(name, default)
    return getattr(candidate, name, default)


@dataclass(frozen=True)
class BackendCostProfile:
    """Operator throughputs in physical units before workload calibration."""

    fixed_ms: float = 0.20
    scan_mb_per_s: float = 2000.0
    index_mb_per_s: float = 650.0
    index_lookup_ms: float = 0.08
    join_rows_per_s: float = 15_000_000.0
    aggregate_rows_per_s: float = 25_000_000.0
    sort_rows_per_s: float = 8_000_000.0
    other_rows_per_s: float = 30_000_000.0
    minimum_row_width_bytes: float = 8.0
    default_row_width_bytes: float = 64.0
    minimum_cluster_scan_fraction: float = 0.05
    maximum_index_scan_fraction: float = 0.20

    def validate(self) -> "BackendCostProfile":
        positive = (
            self.scan_mb_per_s,
            self.index_mb_per_s,
            self.join_rows_per_s,
            self.aggregate_rows_per_s,
            self.sort_rows_per_s,
            self.other_rows_per_s,
            self.minimum_row_width_bytes,
            self.default_row_width_bytes,
        )
        if any((not math.isfinite(float(value))) or float(value) <= 0.0 for value in positive):
            raise ValueError("backend cost-profile throughputs must be finite and positive")
        if not 0.0 < float(self.minimum_cluster_scan_fraction) <= 1.0:
            raise ValueError("minimum_cluster_scan_fraction must be in (0, 1]")
        if not 0.0 < float(self.maximum_index_scan_fraction) <= 1.0:
            raise ValueError("maximum_index_scan_fraction must be in (0, 1]")
        return self

    def prior_cost_units(self) -> np.ndarray:
        """Return a positive backend prior in milliseconds per physical unit.

        The prior keeps calibration well posed when a recent window does not
        independently exercise every operator family.  Completed executions
        update these units; the prior is not used as a synthetic observation.
        """

        self.validate()
        return np.asarray(
            [
                float(self.fixed_ms),
                1000.0 / float(self.scan_mb_per_s),
                1000.0 / float(self.index_mb_per_s),
                1000.0 * _MILLION / float(self.join_rows_per_s),
                1000.0 * _MILLION / float(self.aggregate_rows_per_s),
                1000.0 * _MILLION / float(self.sort_rows_per_s),
                1000.0 * _MILLION / float(self.other_rows_per_s),
                float(self.index_lookup_ms),
            ],
            dtype=float,
        )


@dataclass(frozen=True)
class TableWork:
    table: str
    scan_type: str
    filters: str
    output_rows: float
    source_rows: float
    row_width_bytes: float
    scanned_mb: float

    @property
    def selectivity(self) -> float:
        if self.source_rows <= 0.0:
            return 1.0
        return max(0.0, min(1.0, self.output_rows / self.source_rows))


@dataclass(frozen=True)
class RouteWork:
    scans: Tuple[TableWork, ...] = ()
    join_rows: float = 0.0
    aggregate_rows: float = 0.0
    sort_rows: float = 0.0
    other_rows: float = 0.0
    operator_count: int = 0
    index_lookups: float = 0.0

    @property
    def scan_mb(self) -> float:
        return math.fsum(scan.scanned_mb for scan in self.scans)

    @property
    def sequential_scan_mb(self) -> float:
        return math.fsum(
            scan.scanned_mb
            for scan in self.scans
            if "INDEX" not in str(scan.scan_type).upper()
        )

    @property
    def index_scan_mb(self) -> float:
        return math.fsum(
            scan.scanned_mb
            for scan in self.scans
            if "INDEX" in str(scan.scan_type).upper()
        )

    def feature_vector(self) -> np.ndarray:
        """Physical work units used by the calibrated white-box model."""

        return np.asarray(
            [
                1.0,
                self.sequential_scan_mb,
                self.index_scan_mb,
                max(0.0, float(self.join_rows)) / _MILLION,
                max(0.0, float(self.aggregate_rows)) / _MILLION,
                max(0.0, float(self.sort_rows)) / _MILLION,
                max(0.0, float(self.other_rows)) / _MILLION,
                max(0.0, float(self.index_lookups)),
            ],
            dtype=float,
        )

    def modeled_ms(self, profile: BackendCostProfile) -> float:
        return max(
            0.0,
            float(self.feature_vector() @ profile.prior_cost_units()),
        )

    def with_scans(self, scans: Iterable[TableWork]) -> "RouteWork":
        return replace(self, scans=tuple(scans))


@dataclass(frozen=True)
class CalibratedOperatorCostModel:
    """Non-negative operator cost units calibrated by completed executions.

    Calibration fits multiplicative corrections to a backend prior.  The
    regularized prior handles sparse or collinear workload windows, and Huber
    reweighting prevents one noisy execution from dominating the model.
    """

    units: Tuple[float, ...]
    prior_units: Tuple[float, ...]
    samples: int = 0
    median_relative_error: Optional[float] = None
    p90_relative_error: Optional[float] = None

    @classmethod
    def from_profile(cls, profile: BackendCostProfile) -> "CalibratedOperatorCostModel":
        prior = tuple(float(value) for value in profile.prior_cost_units())
        return cls(units=prior, prior_units=prior)

    def predict_ms(self, work: RouteWork) -> float:
        values = np.asarray(self.units, dtype=float)
        return max(0.0, float(work.feature_vector() @ values))

    def as_dict(self) -> Dict[str, float]:
        return {
            name: float(value)
            for name, value in zip(_COST_UNIT_NAMES, self.units)
        }

    def multiplier_dict(self) -> Dict[str, float]:
        return {
            name: float(value) / max(float(prior), 1e-12)
            for name, value, prior in zip(
                _COST_UNIT_NAMES, self.units, self.prior_units
            )
        }

    @classmethod
    def fit(
        cls,
        profile: BackendCostProfile,
        samples: Sequence[Tuple[RouteWork, float]],
        *,
        prior_strength: float = 2.0,
        minimum_multiplier: float = 0.05,
        maximum_multiplier: float = 20.0,
        huber_iterations: int = 3,
    ) -> "CalibratedOperatorCostModel":
        prior = profile.prior_cost_units()
        clean = [
            (work, float(elapsed_ms))
            for work, elapsed_ms in samples
            if float(elapsed_ms) > 0.0 and math.isfinite(float(elapsed_ms))
        ]
        if not clean:
            return cls.from_profile(profile)

        features = np.vstack([work.feature_vector() for work, _ in clean])
        observed = np.asarray([elapsed for _, elapsed in clean], dtype=float)

        # First learn one platform-wide scale.  The profile describes relative
        # physical costs, but its absolute throughput cannot be assumed to
        # match a different machine, thread count, or storage stack.
        design = features * prior.reshape(1, -1)
        prior_predictions = design @ np.ones(len(prior), dtype=float)
        valid_ratios = observed / np.maximum(prior_predictions, 1e-9)
        valid_ratios = valid_ratios[
            np.isfinite(valid_ratios) & (valid_ratios > 0.0)
        ]
        platform_scale = (
            float(np.median(valid_ratios)) if len(valid_ratios) else 1.0
        )
        platform_scale = max(1e-6, min(1e6, platform_scale))

        # Fit operator-specific corrections around that platform scale.
        # Relative-error weighting keeps long queries from overwhelming
        # shorter completed executions.
        scale_floor = max(0.1, float(np.median(observed)) * 0.10)
        # Squared inverse-latency weights make the least-squares objective a
        # relative-error objective.  This lets short and long execution units
        # inform the calibration without long-running units dominating it.
        base_weights = 1.0 / np.square(np.maximum(observed, scale_floor))
        robust_weights = np.ones_like(observed)
        multipliers = np.full(len(prior), platform_scale, dtype=float)
        regularization = max(1e-6, float(prior_strength))
        lower_bound = platform_scale * max(1e-6, float(minimum_multiplier))
        upper_bound = platform_scale * max(
            float(minimum_multiplier), float(maximum_multiplier)
        )

        for _ in range(max(1, int(huber_iterations))):
            row_weights = np.sqrt(base_weights * robust_weights)
            weighted_design = design * row_weights.reshape(-1, 1)
            weighted_observed = observed * row_weights
            prior_design = math.sqrt(regularization) * np.eye(len(prior))
            prior_target = (
                math.sqrt(regularization)
                * np.full(len(prior), platform_scale, dtype=float)
            )
            fitted = lsq_linear(
                np.vstack((weighted_design, prior_design)),
                np.concatenate((weighted_observed, prior_target)),
                bounds=(
                    np.full(len(prior), lower_bound),
                    np.full(len(prior), upper_bound),
                ),
                method="trf",
                lsmr_tol="auto",
                max_iter=500,
            )
            if not fitted.success or not np.all(np.isfinite(fitted.x)):
                break
            multipliers = np.asarray(fitted.x, dtype=float)
            relative_residual = (
                (design @ multipliers) - observed
            ) / np.maximum(observed, scale_floor)
            center = float(np.median(relative_residual))
            absolute = np.abs(relative_residual - center)
            robust_scale = max(
                1e-6,
                1.4826 * float(np.median(absolute)),
            )
            cutoff = 1.345 * robust_scale
            robust_weights = np.where(
                absolute <= cutoff,
                1.0,
                cutoff / np.maximum(absolute, 1e-12),
            )

        units = prior * multipliers
        predictions = design @ multipliers
        errors = np.abs(predictions - observed) / np.maximum(observed, 1e-9)
        return cls(
            units=tuple(float(value) for value in units),
            prior_units=tuple(float(value) for value in prior),
            samples=len(clean),
            median_relative_error=float(np.median(errors)),
            p90_relative_error=float(np.quantile(errors, 0.90)),
        )


@dataclass(frozen=True)
class ExecutionWorkSegment:
    """Database work observed at one SQL/OpenOps boundary of an execution unit."""

    segment_id: str
    work: RouteWork
    observed_ms: Optional[float] = None
    source: str = "plan"
    record: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)


@dataclass(frozen=True)
class CandidateRoute:
    """Candidate physical work supplied by a backend hypothetical planner."""

    work: RouteWork
    source: str


class CandidateRouteProvider(Protocol):
    def candidate_route(
        self,
        family: str,
        record: Mapping[str, Any],
        candidate: Any,
        current: RouteWork,
    ) -> Optional[CandidateRoute]: ...


@dataclass(frozen=True)
class RouteEstimate:
    current_ms: float
    candidate_ms: float
    saving_ms: float
    source: str
    family: str
    calibrated: bool
    details: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        values = (self.current_ms, self.candidate_ms, self.saving_ms)
        if any(not math.isfinite(float(value)) for value in values):
            raise ValueError("route estimates must be finite")
        if min(float(self.current_ms), float(self.candidate_ms)) < 0.0:
            raise ValueError("route latencies must be nonnegative")
        if float(self.saving_ms) > float(self.current_ms) + 1e-9:
            raise ValueError("route saving cannot exceed current latency")
        expected = float(self.current_ms) - float(self.candidate_ms)
        if abs(float(self.saving_ms) - expected) > 1e-7 * max(1.0, abs(expected)):
            raise ValueError("route saving must equal current minus candidate latency")


@dataclass(frozen=True)
class WorkloadBenefitEstimate:
    """Signed benefit over an explicit set of execution units.

    Units for which the candidate route cannot be derived are reported instead
    of receiving a synthetic zero or speedup.  Repeated units remain repeated,
    so the aggregation preserves the observed workload multiplicity.
    """

    family: str
    requested_units: int
    estimated_units: int
    current_ms: float
    candidate_ms: float
    saving_ms: float
    estimates: Tuple[Tuple[int, RouteEstimate], ...] = ()
    unavailable_units: Tuple[int, ...] = ()

    @property
    def coverage(self) -> float:
        if self.requested_units <= 0:
            return 1.0
        return float(self.estimated_units) / float(self.requested_units)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "family": self.family,
            "requested_units": int(self.requested_units),
            "estimated_units": int(self.estimated_units),
            "coverage": float(self.coverage),
            "current_ms": float(self.current_ms),
            "candidate_ms": float(self.candidate_ms),
            "saving_ms": float(self.saving_ms),
            "unavailable_units": list(self.unavailable_units),
            "units": [
                {"index": int(index), **asdict(estimate)}
                for index, estimate in self.estimates
            ],
        }


class RouteLatencyEstimator(Protocol):
    def prepare(
        self,
        queries: Sequence[Mapping[str, Any]],
        observed_per_query_ms: Mapping[int, float],
        *,
        start_idx: int,
        window_queries: int,
    ) -> Dict[str, Any]: ...

    def estimate_index(
        self,
        query: Mapping[str, Any],
        observed_ms: float,
        candidate: Any,
    ) -> Optional[RouteEstimate]: ...

    def estimate_reusable(
        self,
        query: Mapping[str, Any],
        observed_ms: float,
        candidate: Any,
    ) -> Optional[RouteEstimate]: ...

    def estimate_layout(
        self,
        query: Mapping[str, Any],
        observed_ms: float,
        operation: Mapping[str, Any],
    ) -> Optional[RouteEstimate]: ...

    def report(self) -> Dict[str, Any]: ...


_TYPE_WIDTH_BYTES = {
    "BOOLEAN": 1,
    "TINYINT": 1,
    "SMALLINT": 2,
    "INTEGER": 4,
    "INT": 4,
    "BIGINT": 8,
    "HUGEINT": 16,
    "FLOAT": 4,
    "REAL": 4,
    "DOUBLE": 8,
    "DATE": 4,
    "TIME": 8,
    "TIMESTAMP": 8,
    "TIMESTAMP_TZ": 8,
    "DECIMAL": 16,
    "UUID": 16,
}


class DuckDBRouteLatencyEstimator:
    """Estimate changed route work from DuckDB JSON plans and table metadata."""

    def __init__(
        self,
        connection: Any,
        *,
        base_schema: str = "main",
        table_size_mb: Optional[Mapping[str, float]] = None,
        profile: Optional[BackendCostProfile] = None,
        calibration_max_samples: int = 32,
        calibration_prior_strength: float = 2.0,
        candidate_route_provider: Optional[CandidateRouteProvider] = None,
    ) -> None:
        self._con = connection
        self.base_schema = str(base_schema or "main")
        self.profile = (profile or BackendCostProfile()).validate()
        self.calibration_max_samples = max(1, int(calibration_max_samples))
        self.calibration_prior_strength = max(
            1e-6, float(calibration_prior_strength)
        )
        self.candidate_route_provider = candidate_route_provider
        self._explicit_table_size_mb = {
            str(name).strip().lower(): _finite_nonnegative(size)
            for name, size in (table_size_mb or {}).items()
            if str(name).strip() and _finite_nonnegative(size) > 0.0
        }
        self._lock = threading.RLock()
        self._table_meta: Dict[str, Tuple[float, float, float]] = {}
        self._plan_cache: Dict[str, RouteWork] = {}
        self._calibration_fingerprint: Optional[Tuple[Any, ...]] = None
        self._cost_model = CalibratedOperatorCostModel.from_profile(self.profile)
        self._scale = 1.0
        self._calibration_samples = 0
        self._calibration_median_relative_error: Optional[float] = None
        self._calibration_p90_relative_error: Optional[float] = None
        self._explain_failures = 0

    # ---------- Metadata and plan extraction ----------

    def _table_metadata(self, table: str) -> Tuple[float, float, float]:
        key = str(table or "").strip().strip('"`').split(".")[-1].lower()
        if not key:
            return 0.0, self.profile.default_row_width_bytes, 0.0
        cached = self._table_meta.get(key)
        if cached is not None:
            return cached

        row_count = 0.0
        row_width = 0.0
        size_mb = _finite_nonnegative(self._explicit_table_size_mb.get(key, 0.0))
        try:
            row = self._con.execute(
                "SELECT estimated_size FROM duckdb_tables() "
                "WHERE lower(schema_name)=lower(?) AND lower(table_name)=lower(?) "
                "ORDER BY internal DESC LIMIT 1",
                [self.base_schema, key],
            ).fetchone()
            if row:
                row_count = _finite_nonnegative(row[0])
        except Exception:
            pass
        try:
            rows = self._con.execute(
                "SELECT data_type FROM information_schema.columns "
                "WHERE lower(table_schema)=lower(?) AND lower(table_name)=lower(?) "
                "ORDER BY ordinal_position",
                [self.base_schema, key],
            ).fetchall()
            for (data_type,) in rows:
                dtype = str(data_type or "").upper().split("(", 1)[0]
                if any(token in dtype for token in ("CHAR", "VARCHAR", "STRING", "TEXT")):
                    row_width += 24.0
                elif any(token in dtype for token in ("BLOB", "BYTEA", "BIT")):
                    row_width += 32.0
                else:
                    row_width += float(_TYPE_WIDTH_BYTES.get(dtype, 8))
        except Exception:
            pass
        row_width = max(
            float(self.profile.minimum_row_width_bytes),
            row_width or float(self.profile.default_row_width_bytes),
        )
        if size_mb <= 0.0 and row_count > 0.0:
            size_mb = (row_count * row_width) / _MB
        meta = (float(row_count), float(row_width), float(size_mb))
        self._table_meta[key] = meta
        return meta

    def table_metadata(self, table: str) -> Dict[str, float]:
        row_count, row_width_bytes, size_mb = self._table_metadata(table)
        return {
            "row_count": row_count,
            "row_width_bytes": row_width_bytes,
            "size_mb": size_mb,
        }

    @staticmethod
    def _decode_plan(rows: Sequence[Sequence[Any]]) -> List[Mapping[str, Any]]:
        payload: Any = None
        for row in rows:
            for value in reversed(tuple(row)):
                if not isinstance(value, str):
                    continue
                text = value.strip()
                if not text or text[0] not in "[{":
                    continue
                try:
                    payload = json.loads(text)
                    break
                except Exception:
                    continue
            if payload is not None:
                break
        if isinstance(payload, Mapping):
            payload = [payload]
        if not isinstance(payload, list):
            raise ValueError("DuckDB JSON EXPLAIN did not return a plan list")
        return [node for node in payload if isinstance(node, Mapping)]

    def explain_work(self, sql: str) -> Optional[RouteWork]:
        normalized = re.sub(r"\s+", " ", str(sql or "").strip()).rstrip(";")
        if not normalized:
            return None
        with self._lock:
            cached = self._plan_cache.get(normalized)
            if cached is not None:
                return cached
            try:
                rows = self._con.execute(f"EXPLAIN (FORMAT JSON) {normalized}").fetchall()
                roots = self._decode_plan(rows)
                work = self._work_from_nodes(roots)
            except Exception:
                self._explain_failures += 1
                return None
            self._plan_cache[normalized] = work
            return work

    def _work_from_nodes(self, roots: Sequence[Mapping[str, Any]]) -> RouteWork:
        scans: List[TableWork] = []
        join_rows = 0.0
        aggregate_rows = 0.0
        sort_rows = 0.0
        other_rows = 0.0
        operator_count = 0

        def visit(node: Mapping[str, Any]) -> float:
            nonlocal join_rows, aggregate_rows, sort_rows, other_rows, operator_count
            operator_count += 1
            name = str(node.get("name") or "").strip().upper()
            extra_raw = node.get("extra_info")
            extra = extra_raw if isinstance(extra_raw, Mapping) else {}
            output_rows = _estimated_cardinality(extra)
            child_rows = math.fsum(
                visit(child)
                for child in (node.get("children") or [])
                if isinstance(child, Mapping)
            )
            rows = output_rows if output_rows > 0.0 else child_rows
            if "SCAN" in name:
                table = (
                    str(extra.get("Table") or extra.get("table") or "")
                    .strip()
                    .strip('"`')
                    .split(".")[-1]
                    .lower()
                )
                source_rows, row_width, size_mb = self._table_metadata(table)
                if source_rows <= 0.0:
                    source_rows = max(output_rows, 1.0)
                scan_type = str(extra.get("Type") or name).strip()
                is_index = "INDEX" in scan_type.upper() or "INDEX" in name
                scanned_rows = output_rows if is_index and output_rows > 0.0 else source_rows
                scanned_mb = (
                    size_mb * (scanned_rows / source_rows)
                    if size_mb > 0.0 and source_rows > 0.0
                    else (scanned_rows * row_width) / _MB
                )
                filters = str(extra.get("Filters") or extra.get("Filter") or "")
                scans.append(
                    TableWork(
                        table=table,
                        scan_type=scan_type,
                        filters=filters,
                        output_rows=max(0.0, output_rows),
                        source_rows=max(0.0, source_rows),
                        row_width_bytes=max(self.profile.minimum_row_width_bytes, row_width),
                        scanned_mb=max(0.0, scanned_mb),
                    )
                )
            elif "JOIN" in name or "CROSS_PRODUCT" in name:
                join_rows += max(rows, child_rows)
            elif "AGGREGATE" in name or "GROUP_BY" in name:
                aggregate_rows += max(rows, child_rows)
            elif any(token in name for token in ("ORDER_BY", "SORT", "TOP_N")):
                sort_rows += max(rows, child_rows)
            else:
                other_rows += max(rows, child_rows)
            return max(rows, child_rows)

        for root in roots:
            visit(root)
        return RouteWork(
            scans=tuple(scans),
            join_rows=join_rows,
            aggregate_rows=aggregate_rows,
            sort_rows=sort_rows,
            other_rows=other_rows,
            operator_count=operator_count,
            index_lookups=sum(
                1.0
                for scan in scans
                if "INDEX" in str(scan.scan_type).upper()
            ),
        )

    def _explicit_work(self, record: Mapping[str, Any]) -> Optional[RouteWork]:
        """Read physical work emitted at a controlled non-SQL boundary."""

        nested = record.get("operator_work")
        work_record = nested if isinstance(nested, Mapping) else record
        scan_mb = _mapping_number(
            work_record,
            ("scan_mb", "scanned_mb", "read_mb", "data_volume_mb"),
        )
        if scan_mb is None:
            bytes_read = _mapping_number(
                work_record,
                ("bytes_read", "scan_bytes", "data_volume_bytes"),
            )
            scan_mb = None if bytes_read is None else bytes_read / _MB

        arguments = record.get("arguments")
        arguments = arguments if isinstance(arguments, Mapping) else {}
        table = str(
            work_record.get("table")
            or work_record.get("object")
            or record.get("table")
            or record.get("object")
            or arguments.get("table")
            or arguments.get("object")
            or ""
        ).strip().strip('"`').split(".")[-1].lower()
        source_rows = _mapping_number(
            work_record,
            ("source_rows", "table_rows", "rows_read", "input_rows"),
        ) or 0.0
        output_rows = _mapping_number(
            work_record,
            ("output_rows", "result_rows", "filtered_rows"),
        )
        if output_rows is None:
            output_rows = source_rows
        row_width = _mapping_number(
            work_record,
            ("row_width_bytes", "average_row_width_bytes"),
        ) or float(self.profile.default_row_width_bytes)
        if table and (scan_mb is None or source_rows <= 0.0):
            metadata_rows, metadata_width, metadata_mb = self._table_metadata(table)
            if source_rows <= 0.0:
                source_rows = metadata_rows
            if row_width == float(self.profile.default_row_width_bytes):
                row_width = metadata_width
            if scan_mb is None and metadata_mb > 0.0:
                scan_mb = metadata_mb
        if scan_mb is None and source_rows > 0.0:
            scan_mb = source_rows * row_width / _MB

        filters = str(
            work_record.get("filters")
            or work_record.get("filter")
            or record.get("filters")
            or record.get("predicate")
            or ""
        )
        if not filters:
            columns = record.get("predicate_columns") or record.get("filter_columns")
            if isinstance(columns, (list, tuple, set)):
                filters = " ".join(str(value) for value in columns)
        access_kind = str(
            work_record.get("access_kind")
            or record.get("access_kind")
            or record.get("boundary")
            or "read_relation"
        )
        scans: Tuple[TableWork, ...] = ()
        if scan_mb is not None and scan_mb > 0.0:
            scans = (
                TableWork(
                    table=table,
                    scan_type=access_kind,
                    filters=filters,
                    output_rows=max(0.0, output_rows),
                    source_rows=max(source_rows, output_rows, 1.0),
                    row_width_bytes=max(
                        float(self.profile.minimum_row_width_bytes), row_width
                    ),
                    scanned_mb=max(0.0, scan_mb),
                ),
            )

        join_rows = _mapping_number(work_record, ("join_rows",)) or 0.0
        aggregate_rows = _mapping_number(
            work_record, ("aggregate_rows", "aggregation_rows")
        ) or 0.0
        sort_rows = _mapping_number(work_record, ("sort_rows",)) or 0.0
        other_rows = _mapping_number(
            work_record, ("other_rows", "operator_rows")
        ) or 0.0
        operator_count = int(
            _mapping_number(work_record, ("operator_count",))
            or bool(scans)
            or bool(join_rows or aggregate_rows or sort_rows or other_rows)
        )
        if not scans and not any(
            (join_rows, aggregate_rows, sort_rows, other_rows)
        ):
            return None
        return RouteWork(
            scans=scans,
            join_rows=join_rows,
            aggregate_rows=aggregate_rows,
            sort_rows=sort_rows,
            other_rows=other_rows,
            operator_count=operator_count,
            index_lookups=(
                1.0 if "index" in access_kind.lower() and bool(scans) else 0.0
            ),
        )

    def _segment_from_record(
        self,
        record: Mapping[str, Any],
        *,
        segment_id: str,
        fallback_observed_ms: Optional[float] = None,
        allow_total_fallback: bool = False,
    ) -> Optional[ExecutionWorkSegment]:
        sql = _sql_text(record)
        work = self.explain_work(sql) if sql else self._explicit_work(record)
        if work is None:
            return None
        observed = (
            _database_specific_elapsed_ms(record)
            if _record_is_program(record)
            else _database_elapsed_ms(record)
        )
        if observed is None and allow_total_fallback:
            observed = fallback_observed_ms
        return ExecutionWorkSegment(
            segment_id=str(segment_id),
            work=work,
            observed_ms=observed,
            source="sql_plan" if sql else "openops_work",
            record=dict(record),
        )

    def _execution_segments(
        self,
        record: Mapping[str, Any],
        *,
        total_observed_ms: Optional[float] = None,
    ) -> Tuple[ExecutionWorkSegment, ...]:
        """Extract SQL or OpenOps database boundaries from one execution unit."""

        child_keys = (
            "database_accesses",
            "db_accesses",
            "openops",
            "operations",
            "execution_trace",
            "execution_units",
        )
        child_records: List[Tuple[str, int, Mapping[str, Any]]] = []
        seen: set[int] = set()
        for key in child_keys:
            children = record.get(key)
            if isinstance(children, Mapping):
                children = [children]
            if not isinstance(children, (list, tuple)):
                continue
            for position, child in enumerate(children):
                if not isinstance(child, Mapping) or id(child) in seen:
                    continue
                seen.add(id(child))
                child_records.append((key, position, child))

        segments: List[ExecutionWorkSegment] = []
        # Explicit SQL/OpenOps boundaries are authoritative for a program.
        # A top-level SQL field in such a record is often a summary of one of
        # those boundaries and counting both would duplicate the same work.
        if not (_record_is_program(record) and child_records):
            top = self._segment_from_record(
                record,
                segment_id="unit",
                fallback_observed_ms=total_observed_ms,
                allow_total_fallback=not _record_is_program(record),
            )
            if top is not None:
                segments.append(top)

        for key, position, child in child_records:
            segment = self._segment_from_record(
                child,
                segment_id=f"{key}:{position}",
                allow_total_fallback=False,
            )
            if segment is not None:
                segments.append(segment)
        return tuple(segments)

    # ---------- Calibration ----------

    def prepare(
        self,
        queries: Sequence[Mapping[str, Any]],
        observed_per_query_ms: Mapping[int, float],
        *,
        start_idx: int,
        window_queries: int,
    ) -> Dict[str, Any]:
        upper = len(queries) if int(start_idx) <= 0 else min(len(queries), int(start_idx))
        lower = max(0, upper - max(1, int(window_queries)))
        valid: List[Tuple[int, Optional[float]]] = []
        for index in range(lower, upper):
            raw_ms = observed_per_query_ms.get(index)
            elapsed_ms: Optional[float]
            try:
                parsed = float(raw_ms) if raw_ms is not None else None
            except (TypeError, ValueError):
                parsed = None
            elapsed_ms = (
                parsed
                if parsed is not None and parsed > 0.0 and math.isfinite(parsed)
                else None
            )
            # Program units can expose measured database boundaries even when
            # their total request timing is stored elsewhere.
            has_boundary_timing = any(
                segment.observed_ms is not None and segment.observed_ms > 0.0
                for segment in self._execution_segments(
                    queries[index], total_observed_ms=elapsed_ms
                )
            )
            if elapsed_ms is not None or has_boundary_timing:
                valid.append((index, elapsed_ms))
        valid.sort(key=lambda item: item[0])
        if len(valid) > self.calibration_max_samples:
            # Evenly cover the completed window without workload-dependent sampling.
            step = float(len(valid)) / float(self.calibration_max_samples)
            valid = [valid[min(len(valid) - 1, int(i * step))] for i in range(self.calibration_max_samples)]

        fingerprint = (
            int(start_idx),
            int(window_queries),
            tuple(
                (
                    index,
                    round(float(ms), 6) if ms is not None else None,
                    json.dumps(queries[index], sort_keys=True, default=str),
                )
                for index, ms in valid
            ),
        )
        with self._lock:
            if fingerprint == self._calibration_fingerprint:
                return self.report()
            self._calibration_fingerprint = fingerprint
            self._plan_cache.clear()
            self._table_meta.clear()

            samples: List[Tuple[RouteWork, float]] = []
            for index, elapsed_ms in valid:
                for segment in self._execution_segments(
                    queries[index], total_observed_ms=elapsed_ms
                ):
                    if segment.observed_ms is None or segment.observed_ms <= 0.0:
                        continue
                    samples.append((segment.work, float(segment.observed_ms)))
            self._cost_model = CalibratedOperatorCostModel.fit(
                self.profile,
                samples,
                prior_strength=self.calibration_prior_strength,
            )
            multipliers = tuple(self._cost_model.multiplier_dict().values())
            self._scale = (
                float(statistics.median(multipliers)) if multipliers else 1.0
            )
            self._calibration_samples = int(self._cost_model.samples)
            self._calibration_median_relative_error = (
                self._cost_model.median_relative_error
            )
            self._calibration_p90_relative_error = (
                self._cost_model.p90_relative_error
            )
            return self.report()

    # ---------- Per-family route changes ----------

    def _estimate_segments(
        self,
        *,
        family: str,
        observed_ms: float,
        changed: Sequence[Tuple[ExecutionWorkSegment, CandidateRoute]],
        details: Optional[Dict[str, Any]] = None,
    ) -> Optional[RouteEstimate]:
        if not changed:
            return None
        observed = _finite_nonnegative(observed_ms)
        modeled_rows: List[Dict[str, Any]] = []
        for segment, route in changed:
            current_model = self._cost_model.predict_ms(segment.work)
            candidate_model = self._cost_model.predict_ms(route.work)
            boundary_ms = (
                float(segment.observed_ms)
                if segment.observed_ms is not None
                and math.isfinite(float(segment.observed_ms))
                and float(segment.observed_ms) >= 0.0
                else None
            )
            modeled_rows.append(
                {
                    "segment": segment,
                    "route": route,
                    "current_model_ms": current_model,
                    "candidate_model_ms": candidate_model,
                    "boundary_ms": boundary_ms,
                    "anchor_ms": 0.0,
                    "anchor_source": "model",
                }
            )

        # Anchor the changed portions to measurements before applying the
        # modeled current-to-candidate ratio.  This keeps the execution-unit
        # observation authoritative even when a sparse calibration window
        # over- or under-predicts the absolute current route.
        measured_rows = [row for row in modeled_rows if row["boundary_ms"] is not None]
        measured_total = math.fsum(float(row["boundary_ms"]) for row in measured_rows)
        measured_scale = (
            min(1.0, observed / measured_total)
            if measured_total > 0.0
            else 1.0
        )
        for row in measured_rows:
            row["anchor_ms"] = float(row["boundary_ms"]) * measured_scale
            row["anchor_source"] = "boundary_measurement"

        anchored_measured = math.fsum(float(row["anchor_ms"]) for row in measured_rows)
        remaining_observed = max(0.0, observed - anchored_measured)
        modeled_only_rows = [row for row in modeled_rows if row["boundary_ms"] is None]
        modeled_only_total = math.fsum(
            float(row["current_model_ms"]) for row in modeled_only_rows
        )
        modeled_scale = (
            min(1.0, remaining_observed / modeled_only_total)
            if modeled_only_total > 0.0
            else 0.0
        )
        for row in modeled_only_rows:
            row["anchor_ms"] = float(row["current_model_ms"]) * modeled_scale

        current_affected = math.fsum(float(row["anchor_ms"]) for row in modeled_rows)
        candidate_affected = 0.0
        segment_details: List[Dict[str, Any]] = []
        for row in modeled_rows:
            current_model = float(row["current_model_ms"])
            candidate_model = float(row["candidate_model_ms"])
            anchor_ms = float(row["anchor_ms"])
            if current_model > 1e-12:
                candidate_anchor_ms = anchor_ms * (candidate_model / current_model)
            elif candidate_model <= 1e-12:
                candidate_anchor_ms = 0.0
            else:
                # A candidate that introduces work absent from the current
                # route has no ratio denominator, so retain its calibrated
                # absolute estimate.
                candidate_anchor_ms = candidate_model
            candidate_affected += candidate_anchor_ms
            segment_details.append(
                {
                    "segment_id": row["segment"].segment_id,
                    "anchor_source": row["anchor_source"],
                    "observed_current_ms": round(anchor_ms, 6),
                    "modeled_current_ms": round(current_model, 6),
                    "modeled_candidate_ms": round(candidate_model, 6),
                    "estimated_candidate_ms": round(candidate_anchor_ms, 6),
                    "route_source": row["route"].source,
                }
            )

        unaffected = max(0.0, observed - current_affected)
        candidate_total = max(0.0, unaffected + candidate_affected)
        saving = observed - candidate_total
        current_modeled = math.fsum(
            float(row["current_model_ms"]) for row in modeled_rows
        )
        candidate_modeled = math.fsum(
            float(row["candidate_model_ms"]) for row in modeled_rows
        )
        payload = dict(details or {})
        payload.update(
            {
                "current_modeled_ms": round(current_modeled, 6),
                "candidate_modeled_ms": round(candidate_modeled, 6),
                "measured_unaffected_ms": round(
                    unaffected, 6
                ),
                "measured_affected_ms": round(current_affected, 6),
                "estimated_candidate_affected_ms": round(
                    candidate_affected, 6
                ),
                "estimated_delta_ms": round(
                    candidate_affected - current_affected, 6
                ),
                "measurement_anchor_scale": round(measured_scale, 6),
                "model_anchor_scale": round(modeled_scale, 6),
                "changed_segments": [segment.segment_id for segment, _ in changed],
                "route_sources": sorted({route.source for _, route in changed}),
                "segment_estimates": segment_details,
                "calibration_scale": round(self._scale, 6),
                "calibration_samples": int(self._calibration_samples),
                "calibrated_cost_units": self._cost_model.as_dict(),
            }
        )
        return RouteEstimate(
            current_ms=observed,
            candidate_ms=candidate_total,
            saving_ms=saving,
            source="+".join(payload["route_sources"]),
            family=family,
            calibrated=self._calibration_samples > 0,
            details=payload,
        )

    def _provider_route(
        self,
        family: str,
        record: Mapping[str, Any],
        candidate: Any,
        current: RouteWork,
    ) -> Optional[CandidateRoute]:
        if self.candidate_route_provider is None:
            return None
        try:
            route = self.candidate_route_provider.candidate_route(
                family, record, candidate, current
            )
        except Exception:
            return None
        if route is None or not isinstance(route.work, RouteWork):
            return None
        return route

    def _index_candidate_route(
        self,
        segment: ExecutionWorkSegment,
        candidate: Any,
    ) -> Optional[Tuple[CandidateRoute, Dict[str, Any]]]:
        current = segment.work
        provided = self._provider_route(
            "index", segment.record, candidate, current
        )
        if provided is not None:
            return provided, {}

        table = (
            str(_candidate_field(candidate, "table", "") or "")
            .strip()
            .strip('"`')
            .split(".")[-1]
            .lower()
        )
        cols = [
            str(col).strip().strip('"`').lower()
            for col in (_candidate_field(candidate, "cols", []) or [])
            if str(col).strip()
        ]
        if not table or not cols:
            return None

        selectivities: List[float] = []
        new_scans: List[TableWork] = []
        index_lookups = 0.0
        for scan in current.scans:
            if scan.table != table or not _mentions_identifier(scan.filters, cols[0]):
                new_scans.append(scan)
                continue
            selectivity = scan.selectivity
            if (
                selectivity <= 0.0
                or selectivity > float(self.profile.maximum_index_scan_fraction)
            ):
                new_scans.append(scan)
                continue
            qualifying_rows = max(1.0, scan.output_rows)
            candidate_mb = (qualifying_rows * scan.row_width_bytes) / _MB
            new_scans.append(
                replace(
                    scan,
                    scan_type="Hypothetical Index Scan",
                    scanned_mb=max(0.0, candidate_mb),
                )
            )
            index_lookups += 1.0
            selectivities.append(selectivity)
        if not selectivities:
            return None

        candidate_work = replace(
            current,
            scans=tuple(new_scans),
            index_lookups=current.index_lookups + index_lookups,
        )
        return (
            CandidateRoute(
                candidate_work, "duckdb_json_plan+cardinality"
            ),
            {
                "table": table,
                "columns": cols,
                "scan_selectivity": round(min(selectivities), 8),
                "current_scan_mb": round(current.scan_mb, 6),
                "candidate_scan_mb": round(candidate_work.scan_mb, 6),
                "scan_mb_avoided": round(
                    max(0.0, current.scan_mb - candidate_work.scan_mb), 6
                ),
            },
        )

    def estimate_index(
        self,
        query: Mapping[str, Any],
        observed_ms: float,
        candidate: Any,
    ) -> Optional[RouteEstimate]:
        changed: List[Tuple[ExecutionWorkSegment, CandidateRoute]] = []
        detail_rows: List[Dict[str, Any]] = []
        for segment in self._execution_segments(
            query, total_observed_ms=observed_ms
        ):
            result = self._index_candidate_route(segment, candidate)
            if result is None:
                continue
            route, segment_details = result
            changed.append((segment, route))
            if segment_details:
                detail_rows.append(segment_details)
        details: Dict[str, Any] = {"affected_accesses": detail_rows}
        if len(detail_rows) == 1:
            details.update(detail_rows[0])
        return self._estimate_segments(
            family="index",
            observed_ms=observed_ms,
            changed=changed,
            details=details,
        )

    def _reusable_candidate_work(
        self,
        current: Optional[RouteWork],
        candidate: Any,
    ) -> Optional[Tuple[RouteWork, Dict[str, Any]]]:
        size_mb = 0.0
        for field_name in ("estimated_size_mb", "size_mb"):
            size_mb = _finite_nonnegative(
                _candidate_field(candidate, field_name, 0.0)
            )
            if size_mb > 0.0:
                break
        row_count = _finite_nonnegative(
            _candidate_field(candidate, "row_count", 0.0)
        )
        if size_mb <= 0.0 and row_count > 0.0:
            size_mb = (row_count * float(self.profile.default_row_width_bytes)) / _MB
        if size_mb <= 0.0:
            return None

        mvid = str(_candidate_field(candidate, "mvid", "") or "").upper()
        repeat_seed = mvid.startswith("SEED_R")
        candidate_scan = TableWork(
            table=str(
                _candidate_field(candidate, "name", "reusable_result")
                or "reusable_result"
            ).lower(),
            scan_type="Reusable Result Scan",
            filters="",
            output_rows=max(1.0, row_count),
            source_rows=max(1.0, row_count),
            row_width_bytes=max(
                self.profile.minimum_row_width_bytes,
                (size_mb * _MB) / max(1.0, row_count) if row_count > 0.0 else self.profile.default_row_width_bytes,
            ),
            scanned_mb=size_mb,
        )
        candidate_work = RouteWork(
            scans=(candidate_scan,),
            join_rows=0.0,
            aggregate_rows=(
                0.0
                if repeat_seed or current is None
                else current.aggregate_rows
            ),
            sort_rows=(
                0.0 if repeat_seed or current is None else current.sort_rows
            ),
            other_rows=(
                0.0 if repeat_seed or current is None else current.other_rows
            ),
            operator_count=(
                1
                if repeat_seed or current is None
                else max(1, current.operator_count - len(current.scans))
            ),
        )
        return candidate_work, {
            "candidate_size_mb": round(size_mb, 6),
            "candidate_rows": round(row_count, 3),
            "repeat_seed": bool(repeat_seed),
        }

    @staticmethod
    def _whole_unit_replacement(query: Mapping[str, Any], candidate: Any) -> bool:
        scope = str(
            _candidate_field(candidate, "replacement_scope", "") or ""
        ).lower()
        if scope in {"unit", "whole_unit", "program", "whole_program"}:
            return True
        unit_id = str(
            query.get("execution_unit_id")
            or query.get("unit_id")
            or query.get("id")
            or ""
        )
        replaced = _candidate_field(candidate, "replaces_unit_ids", ()) or ()
        return bool(unit_id and unit_id in {str(value) for value in replaced})

    def estimate_reusable(
        self,
        query: Mapping[str, Any],
        observed_ms: float,
        candidate: Any,
    ) -> Optional[RouteEstimate]:
        segments = self._execution_segments(
            query, total_observed_ms=observed_ms
        )
        changed: List[Tuple[ExecutionWorkSegment, CandidateRoute]] = []
        detail_rows: List[Dict[str, Any]] = []
        for segment in segments:
            provided = self._provider_route(
                "reusable", segment.record, candidate, segment.work
            )
            if provided is not None:
                changed.append((segment, provided))
                continue
            built = self._reusable_candidate_work(segment.work, candidate)
            if built is None:
                continue
            candidate_work, segment_details = built
            changed.append(
                (
                    segment,
                    CandidateRoute(
                        candidate_work, "duckdb_json_plan+result_size"
                    ),
                )
            )
            segment_details.update(
                {
                    "current_scan_mb": round(segment.work.scan_mb, 6),
                    "candidate_scan_mb": round(candidate_work.scan_mb, 6),
                }
            )
            detail_rows.append(segment_details)

        if changed:
            details: Dict[str, Any] = {"affected_accesses": detail_rows}
            if len(detail_rows) == 1:
                details.update(detail_rows[0])
            return self._estimate_segments(
                family="reusable",
                observed_ms=observed_ms,
                changed=changed,
                details=details,
            )

        # A program without a SQL plan can still be replaced as one explicit
        # execution unit.  The scope must be declared; it is never inferred
        # from free-form program text.
        if not self._whole_unit_replacement(query, candidate):
            return None
        built = self._reusable_candidate_work(None, candidate)
        if built is None:
            return None
        candidate_work, details = built
        candidate_ms = self._cost_model.predict_ms(candidate_work)
        observed = _finite_nonnegative(observed_ms)
        details.update(
            {
                "replacement_scope": "whole_execution_unit",
                "calibration_samples": int(self._calibration_samples),
                "calibrated_cost_units": self._cost_model.as_dict(),
            }
        )
        return RouteEstimate(
            current_ms=observed,
            candidate_ms=candidate_ms,
            saving_ms=observed - candidate_ms,
            source="execution_unit_measurement+result_size",
            family="reusable",
            calibrated=self._calibration_samples > 0,
            details=details,
        )

    @staticmethod
    def _layout_columns(operation: Mapping[str, Any]) -> List[str]:
        op_type = str(operation.get("op") or "").strip().upper()
        values: List[Any] = []
        if op_type == "PARTITION":
            values = list(operation.get("partition_by") or [])
        else:
            values = list(operation.get("keys") or operation.get("cols") or operation.get("predicates") or [])
        columns: List[str] = []
        for value in values:
            if isinstance(value, Mapping):
                column = str(value.get("col") or value.get("column") or "").strip().lower()
            else:
                text = str(value or "")
                match = re.search(r"[a-z_][a-z0-9_]*", text.lower())
                column = match.group(0) if match else ""
            if column and column not in columns:
                columns.append(column)
        return columns

    def _layout_candidate_route(
        self,
        segment: ExecutionWorkSegment,
        operation: Mapping[str, Any],
    ) -> Optional[Tuple[CandidateRoute, Dict[str, Any]]]:
        current = segment.work
        provided = self._provider_route(
            "layout", segment.record, operation, current
        )
        if provided is not None:
            return provided, {}
        op_type = str(operation.get("op") or "").strip().upper()
        table = str(operation.get("table") or "").strip().strip('"`').split(".")[-1].lower()
        columns = self._layout_columns(operation)
        if not op_type or not table:
            return None

        changed = False
        ratios: List[float] = []
        new_scans: List[TableWork] = []
        for scan in current.scans:
            if scan.table != table:
                new_scans.append(scan)
                continue
            predicate_hits = [column for column in columns if _mentions_identifier(scan.filters, column)]
            if op_type != "TUNE_FILE" and columns and not predicate_hits:
                new_scans.append(scan)
                continue
            selectivity = max(0.0, min(1.0, scan.selectivity))
            if op_type == "PARTITION":
                scan_fraction = max(float(self.profile.minimum_cluster_scan_fraction), selectivity)
            elif op_type == "MDDL":
                scan_fraction = max(float(self.profile.minimum_cluster_scan_fraction), selectivity)
            elif op_type == "ZORDER":
                exponent = 0.75 if len(predicate_hits) >= 2 else 0.50
                scan_fraction = max(float(self.profile.minimum_cluster_scan_fraction), selectivity ** exponent)
            elif op_type == "CLUSTER_SORT":
                scan_fraction = max(float(self.profile.minimum_cluster_scan_fraction), math.sqrt(selectivity))
            elif op_type == "TUNE_FILE":
                scan_fraction = 0.90
            else:
                return None
            scan_fraction = max(0.0, min(1.0, scan_fraction))
            if scan_fraction >= 1.0:
                new_scans.append(scan)
                continue
            new_scans.append(replace(scan, scanned_mb=scan.scanned_mb * scan_fraction))
            changed = True
            ratios.append(scan_fraction)
        if not changed:
            return None

        candidate_work = current.with_scans(new_scans)
        return (
            CandidateRoute(
                candidate_work, "duckdb_json_plan+layout_scan_fraction"
            ),
            {
                "operation": op_type,
                "table": table,
                "columns": columns,
                "candidate_scan_fraction": round(min(ratios), 8),
                "current_scan_mb": round(current.scan_mb, 6),
                "candidate_scan_mb": round(candidate_work.scan_mb, 6),
            },
        )

    def estimate_layout(
        self,
        query: Mapping[str, Any],
        observed_ms: float,
        operation: Mapping[str, Any],
    ) -> Optional[RouteEstimate]:
        changed: List[Tuple[ExecutionWorkSegment, CandidateRoute]] = []
        detail_rows: List[Dict[str, Any]] = []
        for segment in self._execution_segments(
            query, total_observed_ms=observed_ms
        ):
            result = self._layout_candidate_route(segment, operation)
            if result is None:
                continue
            route, segment_details = result
            changed.append((segment, route))
            if segment_details:
                detail_rows.append(segment_details)
        details: Dict[str, Any] = {"affected_accesses": detail_rows}
        if len(detail_rows) == 1:
            details.update(detail_rows[0])
        return self._estimate_segments(
            family="layout",
            observed_ms=observed_ms,
            changed=changed,
            details=details,
        )

    def report(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "model": "calibrated_operator_work",
                "model_version": 3,
                "backend": "duckdb",
                "profile": asdict(self.profile),
                "calibration_scale": float(self._scale),
                "calibration_samples": int(self._calibration_samples),
                "calibration_median_relative_error": self._calibration_median_relative_error,
                "calibration_p90_relative_error": self._calibration_p90_relative_error,
                "calibration_error_scope": "in_sample_fit",
                "calibrated_cost_units": self._cost_model.as_dict(),
                "cost_unit_multipliers": self._cost_model.multiplier_dict(),
                "calibration_method": "regularized_nonnegative_huber",
                "latency_anchor": "observed_execution_unit_changed_work_ratio",
                "explain_failures": int(self._explain_failures),
                "plan_cache_entries": int(len(self._plan_cache)),
            }


def estimate_workload_benefit(
    estimator: RouteLatencyEstimator,
    family: str,
    execution_units: Sequence[Mapping[str, Any]],
    observed_per_unit_ms: Mapping[int, float],
    candidate: Any,
    *,
    unit_indices: Optional[Iterable[int]] = None,
) -> WorkloadBenefitEstimate:
    """Aggregate one candidate over an explicit observed workload.

    This helper performs no recurrence or future-workload projection.  The
    caller chooses the execution units, preserving a clean boundary between
    route estimation and workload forecasting.
    """

    methods = {
        "index": "estimate_index",
        "reusable": "estimate_reusable",
        "reusable_computation": "estimate_reusable",
        "layout": "estimate_layout",
        "schema_layout": "estimate_layout",
    }
    normalized_family = str(family or "").strip().lower()
    method_name = methods.get(normalized_family)
    if method_name is None:
        raise ValueError(f"unsupported candidate family: {family!r}")
    method = getattr(estimator, method_name)
    if unit_indices is None:
        indices = list(range(len(execution_units)))
    else:
        indices = [int(index) for index in unit_indices]
    if len(indices) != len(set(indices)):
        raise ValueError("unit_indices must not contain duplicates")

    estimates: List[Tuple[int, RouteEstimate]] = []
    unavailable: List[int] = []
    for index in indices:
        if index < 0 or index >= len(execution_units):
            raise IndexError(f"execution-unit index out of range: {index}")
        raw_observed = observed_per_unit_ms.get(index)
        try:
            observed_ms = float(raw_observed) if raw_observed is not None else 0.0
        except (TypeError, ValueError):
            observed_ms = 0.0
        if not math.isfinite(observed_ms) or observed_ms <= 0.0:
            unavailable.append(index)
            continue
        estimate = method(execution_units[index], observed_ms, candidate)
        if estimate is None:
            unavailable.append(index)
            continue
        estimates.append((index, estimate))

    current_ms = math.fsum(estimate.current_ms for _, estimate in estimates)
    candidate_ms = math.fsum(estimate.candidate_ms for _, estimate in estimates)
    return WorkloadBenefitEstimate(
        family=normalized_family,
        requested_units=len(indices),
        estimated_units=len(estimates),
        current_ms=current_ms,
        candidate_ms=candidate_ms,
        saving_ms=current_ms - candidate_ms,
        estimates=tuple(estimates),
        unavailable_units=tuple(unavailable),
    )


def explain_route_work_units(connection: Any, sql: str, *, base_schema: str = "main") -> Optional[float]:
    """Return comparable physical-plan work for rewrite ranking."""

    estimator = DuckDBRouteLatencyEstimator(connection, base_schema=base_schema)
    work = estimator.explain_work(sql)
    if work is None:
        return None
    value = work.modeled_ms(estimator.profile)
    return value if math.isfinite(value) and value >= 0.0 else None
