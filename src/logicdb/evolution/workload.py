"""Modality-neutral data-access footprints for LogicDB Evolution.

A footprint records the observed data boundary: resolved SQL relations or
OpenOps reads that feed sandboxed Python. This executable lineage determines
whether a physical action can affect an execution unit.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

try:
    import sqlglot
    from sqlglot import exp
except Exception:  # pragma: no cover - the fallback remains deterministic.
    sqlglot = None
    exp = None


Record = Mapping[str, Any]


def _canon_name(value: Any) -> str:
    text = str(value or "").strip().lower().replace('"', "").replace("`", "")
    text = re.sub(r"\s+", "", text)
    return text


def _canon_token(value: Any) -> str:
    text = str(value or "").strip().lower()
    return re.sub(r"[^a-z0-9_.:-]+", "_", text).strip("_")


def _items(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _strings(value: Any) -> List[str]:
    result: List[str] = []
    for item in _items(value):
        if isinstance(item, Mapping):
            for key in ("name", "table", "object", "relation", "id", "relation"):
                if item.get(key) not in (None, ""):
                    result.append(str(item[key]))
                    break
        elif item not in (None, ""):
            result.append(str(item))
    return result


def _first(record: Record, keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if record.get(key) not in (None, "", [], {}):
            return record[key]
    return default


def _walk(value: Any) -> Iterable[Tuple[str, Any]]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            yield str(key), child
            yield from _walk(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _walk(child)


def _stable_id(prefix: str, payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return prefix + hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def _normalized_sql(sql: str) -> str:
    return re.sub(r"\s+", " ", str(sql or "").strip().rstrip(";")).lower()


def _record_key(record: Record, position: int) -> str:
    value = _first(
        record,
        (
            "execution_unit_id",
            "request_id",
            "query_id",
            "trace_id",
            "obs_id",
            "example_id",
            "task_id",
            "turn_id",
            "idx",
            "id",
        ),
    )
    return str(value) if value is not None else "record:%d" % position


@dataclass(frozen=True, order=True)
class ObjectAccess:
    """One observed read boundary inside an execution unit."""

    object_name: str
    source_kind: str = "base"
    access_kind: str = "read"
    columns: Tuple[str, ...] = ()
    pushdown_capable: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_name": self.object_name,
            "source_kind": self.source_kind,
            "access_kind": self.access_kind,
            "columns": list(self.columns),
            "pushdown_capable": self.pushdown_capable,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ObjectAccess":
        return cls(
            object_name=str(payload.get("object_name", "")),
            source_kind=str(payload.get("source_kind", "base")),
            access_kind=str(payload.get("access_kind", "read")),
            columns=tuple(str(value) for value in payload.get("columns", ())),
            pushdown_capable=bool(payload.get("pushdown_capable", False)),
        )


@dataclass(frozen=True)
class DataAccessFootprint:
    """A validated SQL/Python execution unit represented at its data boundary."""

    unit_id: str
    request_key: str
    database: str
    execution_mode: str
    accesses: Tuple[ObjectAccess, ...]
    operation_shape: Tuple[str, ...]
    result_grain: str
    frequency: int = 1
    waypoint_id: str = ""
    predicate_columns: Tuple[str, ...] = ()
    join_columns: Tuple[str, ...] = ()
    grouping_columns: Tuple[str, ...] = ()
    ordering_columns: Tuple[str, ...] = ()
    unresolved_columns: Tuple[str, ...] = ()
    observed_cost_ms: float = 0.0
    result_digest: str = ""
    sql_fingerprint: str = ""
    validated: bool = True
    analytical_evidence: bool = False
    provenance: Tuple[str, ...] = ()
    request_keys: Tuple[str, ...] = ()

    @property
    def base_objects(self) -> Tuple[str, ...]:
        return tuple(
            sorted(
                {
                    access.object_name
                    for access in self.accesses
                    if access.source_kind == "base"
                }
            )
        )

    @property
    def reusable_computation_objects(self) -> Tuple[str, ...]:
        return tuple(
            sorted(
                {
                    access.object_name
                    for access in self.accesses
                    if access.source_kind == "reusable_computation"
                }
            )
        )

    def access_ids(self) -> Tuple[Tuple[str, str], ...]:
        return tuple((self.unit_id, name) for name in self.base_objects)

    @property
    def member_request_keys(self) -> Tuple[str, ...]:
        return self.request_keys or (self.request_key,)

    def canonical_key(self) -> Tuple[Any, ...]:
        return (
            self.database,
            self.execution_mode,
            self.accesses,
            self.operation_shape,
            self.result_grain,
            self.predicate_columns,
            self.join_columns,
            self.grouping_columns,
            self.ordering_columns,
            self.unresolved_columns,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "request_key": self.request_key,
            "database": self.database,
            "execution_mode": self.execution_mode,
            "accesses": [access.to_dict() for access in self.accesses],
            "operation_shape": list(self.operation_shape),
            "result_grain": self.result_grain,
            "frequency": self.frequency,
            "waypoint_id": self.waypoint_id,
            "predicate_columns": list(self.predicate_columns),
            "join_columns": list(self.join_columns),
            "grouping_columns": list(self.grouping_columns),
            "ordering_columns": list(self.ordering_columns),
            "unresolved_columns": list(self.unresolved_columns),
            "observed_cost_ms": self.observed_cost_ms,
            "result_digest": self.result_digest,
            "sql_fingerprint": self.sql_fingerprint,
            "validated": self.validated,
            "analytical_evidence": self.analytical_evidence,
            "provenance": list(self.provenance),
            "request_keys": list(self.member_request_keys),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DataAccessFootprint":
        return cls(
            unit_id=str(payload.get("unit_id", "")),
            request_key=str(payload.get("request_key", "")),
            database=str(payload.get("database", "unknown")),
            execution_mode=str(payload.get("execution_mode", "inspect")),
            accesses=tuple(
                ObjectAccess.from_dict(value)
                for value in payload.get("accesses", ())
                if isinstance(value, Mapping)
            ),
            operation_shape=tuple(
                str(value) for value in payload.get("operation_shape", ())
            ),
            result_grain=str(payload.get("result_grain", "unspecified")),
            frequency=max(1, int(payload.get("frequency", 1) or 1)),
            waypoint_id=str(payload.get("waypoint_id", "")),
            predicate_columns=tuple(
                str(value) for value in payload.get("predicate_columns", ())
            ),
            join_columns=tuple(
                str(value) for value in payload.get("join_columns", ())
            ),
            grouping_columns=tuple(
                str(value) for value in payload.get("grouping_columns", ())
            ),
            ordering_columns=tuple(
                str(value) for value in payload.get("ordering_columns", ())
            ),
            unresolved_columns=tuple(
                str(value) for value in payload.get("unresolved_columns", ())
            ),
            observed_cost_ms=max(
                0.0, float(payload.get("observed_cost_ms", 0.0) or 0.0)
            ),
            result_digest=str(payload.get("result_digest", "")),
            sql_fingerprint=str(payload.get("sql_fingerprint", "")),
            validated=bool(payload.get("validated", True)),
            analytical_evidence=bool(payload.get("analytical_evidence", False)),
            provenance=tuple(str(value) for value in payload.get("provenance", ())),
            request_keys=tuple(
                str(value) for value in payload.get("request_keys", ())
            ),
        )


def _sql_table_identity(table: Any) -> str:
    parts = [
        _canon_name(getattr(table, "catalog", "")),
        _canon_name(getattr(table, "db", "")),
        _canon_name(getattr(table, "name", "")),
    ]
    return ".".join(part for part in parts if part)


def _sql_lineage(
    sql: str, dialect: str
) -> Tuple[Set[str], Dict[str, Set[str]], Set[str]]:
    tables: Set[str] = set()
    columns_by_table: Dict[str, Set[str]] = {}
    unresolved_columns: Set[str] = set()
    if not sql:
        return tables, columns_by_table, unresolved_columns
    if sqlglot is not None and exp is not None:
        parsed = None
        for candidate in (dialect, "duckdb", "postgres", ""):
            try:
                parsed = sqlglot.parse_one(sql, read=candidate or None)
                break
            except Exception:
                continue
        if parsed is not None:
            cte_names = {
                _canon_name(cte.alias_or_name)
                for cte in parsed.find_all(exp.CTE)
                if _canon_name(cte.alias_or_name)
            }
            aliases: Dict[str, str] = {}
            for table in parsed.find_all(exp.Table):
                name = _sql_table_identity(table)
                if name and name not in cte_names:
                    tables.add(name)
                    columns_by_table.setdefault(name, set())
                    aliases[_canon_name(table.alias_or_name)] = name
                    aliases[_canon_name(table.name)] = name
                    aliases[name] = name
            for column in parsed.find_all(exp.Column):
                name = _canon_name(column.name)
                if not name:
                    continue
                qualifier = _canon_name(column.table)
                resolved = aliases.get(qualifier) if qualifier else ""
                if resolved:
                    columns_by_table.setdefault(resolved, set()).add(name)
                elif len(tables) == 1:
                    columns_by_table.setdefault(next(iter(tables)), set()).add(
                        name
                    )
                else:
                    unresolved_columns.add(name)
            return tables, columns_by_table, unresolved_columns

    for match in re.finditer(
        r"\b(?:from|join)\s+([a-zA-Z_][\w.$]*)", sql, re.IGNORECASE
    ):
        tables.add(_canon_name(match.group(1)))
    return tables, columns_by_table, unresolved_columns


def _explicit_tables(record: Record) -> Set[str]:
    tables: Set[str] = set()
    table_keys = {
        "table",
        "tables",
        "read_table",
        "read_tables",
        "source_table",
        "source_tables",
        "base_table",
        "base_tables",
        "referenced_table",
        "referenced_tables",
        "relations",
        "objects",
    }
    for key, value in _walk(record):
        if key.lower() in table_keys:
            tables.update(
                _canon_name(item)
                for item in _strings(value)
                if _canon_name(item)
            )

    code = record.get("subagent_outputs")
    if isinstance(code, Mapping):
        code = code.get("code")
    if isinstance(code, Mapping):
        summary = code.get("read_table_summary")
        if isinstance(summary, Mapping):
            tables.update(
                _canon_name(item)
                for item in _strings(summary.get("tables"))
                if _canon_name(item)
            )
    return tables


def _reusable_computation_tables(record: Record, known_relations: Set[str]) -> Set[str]:
    reusable_computations = set(known_relations.intersection(_explicit_tables(record)))
    for key in (
        "reusable_computation",
        "reusable_computations",
        "reusable_computation_table",
        "reusable_computation_tables",
        "mv_tables_used",
        "selected_reusable_computation",
        "selected_reusable_computations",
    ):
        for nested_key, value in _walk(record):
            if nested_key.lower() == key:
                reusable_computations.update(
                    _canon_name(item)
                    for item in _strings(value)
                    if _canon_name(item)
                )
    return reusable_computations


def _tool_accesses(record: Record) -> List[Tuple[str, str, bool]]:
    accesses: List[Tuple[str, str, bool]] = []
    for _, value in _walk(record):
        if not isinstance(value, Mapping):
            continue
        tool = str(
            value.get("tool")
            or value.get("name")
            or value.get("action")
            or value.get("operation")
            or ""
        ).strip().lower()
        if tool not in {
            "execute",
            "read_relation",
            "select_relation",
            "query_sql",
            "read_table",
        }:
            continue
        tool = {
            "query_sql": "execute",
            "read_table": "read_relation",
        }.get(tool, tool)
        arguments = value.get("arguments") or value.get("args") or value
        if not isinstance(arguments, Mapping):
            arguments = {}
        name = _first(
            arguments,
            ("table", "table_name", "relation", "reusable_computation", "name"),
            "",
        )
        name = _canon_name(name)
        if not name:
            continue
        filtered = bool(
            _first(
                arguments,
                ("predicate", "predicates", "filter", "filters", "where", "sql"),
                None,
            )
        )
        accesses.append((name, tool, filtered or tool == "execute"))
    return accesses


def _columns(record: Record, keys: Set[str]) -> Tuple[str, ...]:
    result: Set[str] = set()
    for key, value in _walk(record):
        if key.lower() in keys:
            result.update(
                _canon_name(item)
                for item in _strings(value)
                if _canon_name(item)
            )
    return tuple(sorted(result))


def _operation_shape(record: Record, sql: str, code: str) -> Tuple[str, ...]:
    shape: Set[str] = set()
    for key, value in _walk(record):
        if key.lower() in {"operation", "operations", "operator", "operators", "shape"}:
            shape.update(
                _canon_token(item)
                for item in _strings(value)
                if _canon_token(item)
            )
    text = "%s %s" % (sql, code)
    tests = (
        ("join", r"\bjoin\b|\.merge\s*\("),
        ("filter", r"\bwhere\b|\.query\s*\(|\[[^\]]*(?:==|>|<)[^\]]*\]"),
        ("aggregate", r"\bgroup\s+by\b|\.groupby\s*\(|\b(sum|avg|count|min|max)\s*\("),
        ("order", r"\border\s+by\b|\.sort_values\s*\("),
        ("window", r"\bover\s*\("),
        ("python", r"\b(pandas|dataframe|groupby|merge|execute_python)\b"),
    )
    for token, pattern in tests:
        if re.search(pattern, text, re.IGNORECASE):
            shape.add(token)
    return tuple(sorted(shape or {"read"}))


def _validated(record: Record) -> bool:
    if "validated" in record:
        return bool(record["validated"])
    if "ok" in record:
        return bool(record["ok"])
    status = str(
        _first(
            record,
            ("validation_status", "result_status", "status"),
            "",
        )
    ).lower()
    if status in {"failed", "error", "invalid", "mismatch", "rolled_back"}:
        return False
    return True


def _observed_ms(record: Record) -> float:
    for key in ("observed_cost_ms", "latency_ms", "execution_ms", "runtime_ms"):
        try:
            if record.get(key) is not None:
                return max(0.0, float(record[key]))
        except (TypeError, ValueError):
            pass
    try:
        return max(0.0, 1000.0 * float(record.get("latency_seconds", 0.0) or 0.0))
    except (TypeError, ValueError):
        return 0.0


def build_data_access_footprint(
    record: Record,
    *,
    position: int = 0,
    benchmark: str = "workload",
    dialect: str = "duckdb",
    known_relations: Iterable[str] = (),
) -> DataAccessFootprint:
    """Compile one observed SQL/Python record into a deterministic footprint."""

    known = {_canon_name(item) for item in known_relations if _canon_name(item)}
    request_key = _record_key(record, position)
    sql = str(_first(record, ("sql", "query_sql", "statement", "query"), ""))
    code = str(_first(record, ("code", "python", "python_code"), ""))
    database = _canon_name(
        _first(record, ("database", "database_id", "db_id", "db", "catalog"), "unknown")
    )
    sql_tables, sql_columns_by_table, unresolved_sql_columns = _sql_lineage(
        sql, dialect
    )
    explicit = _explicit_tables(record)
    tool_accesses = _tool_accesses(record)
    all_tables = set(sql_tables) | explicit | {item[0] for item in tool_accesses}
    reusable_computations = _reusable_computation_tables(record, known) | known.intersection(all_tables)

    accesses: Dict[Tuple[str, str], ObjectAccess] = {}
    for table in sorted(all_tables):
        kind = "reusable_computation" if table in reusable_computations else "base"
        access_kind = "execute" if table in sql_tables else "read_relation"
        pushdown = table in sql_tables
        for observed, tool, filtered in tool_accesses:
            if observed == table:
                access_kind = tool
                pushdown = pushdown or filtered
        columns = (
            tuple(sorted(sql_columns_by_table.get(table, ())))
            if table in sql_tables
            else ()
        )
        accesses[(table, kind)] = ObjectAccess(
            object_name=table,
            source_kind=kind,
            access_kind=access_kind,
            columns=columns,
            pushdown_capable=pushdown,
        )

    mode_parts = []
    if sql:
        mode_parts.append("sql")
    if code or any(tool == "execute_python" for tool, _ in _walk(record)):
        mode_parts.append("python")
    if not mode_parts and tool_accesses:
        mode_parts.append(
            "python" if any(t[1] == "read_relation" for t in tool_accesses) else "sql"
        )
    execution_mode = "hybrid" if len(set(mode_parts)) > 1 else (mode_parts[0] if mode_parts else "inspect")

    predicate_columns = _columns(
        record, {"predicate_columns", "filter_columns", "where_columns"}
    )
    join_columns = _columns(record, {"join_columns", "join_keys"})
    grouping_columns = _columns(record, {"grouping_columns", "group_by"})
    ordering_columns = _columns(record, {"ordering_columns", "order_by"})
    grain_value = _first(
        record,
        ("result_grain", "grain", "grouping_grain", "answer_grain", "output_grain"),
        "",
    )
    if isinstance(grain_value, (list, tuple, set)):
        result_grain = "+".join(
            sorted(_canon_name(item) for item in grain_value if _canon_name(item))
        )
    else:
        result_grain = _canon_name(grain_value) or (
            "+".join(grouping_columns) if grouping_columns else "unspecified"
        )
    sql_fingerprint = (
        hashlib.sha256(_normalized_sql(sql).encode("utf-8")).hexdigest()[:20]
        if sql
        else ""
    )
    waypoint_id = str(
        _first(record, ("waypoint_id", "active_waypoint", "waypoint"), "")
    )
    identity = {
        "benchmark": benchmark,
        "request": request_key,
        "waypoint": waypoint_id,
        "mode": execution_mode,
        "accesses": [
            (
                item.object_name,
                item.source_kind,
                item.access_kind,
                item.columns,
                item.pushdown_capable,
            )
            for item in sorted(accesses.values())
        ],
        "shape": _operation_shape(record, sql, code),
        "grain": result_grain,
        "sql": sql_fingerprint,
    }
    return DataAccessFootprint(
        unit_id=_stable_id("du:", identity),
        request_key=request_key,
        database=database,
        execution_mode=execution_mode,
        accesses=tuple(sorted(accesses.values())),
        operation_shape=tuple(identity["shape"]),
        result_grain=result_grain,
        frequency=max(1, int(record.get("frequency", 1) or 1)),
        waypoint_id=waypoint_id,
        predicate_columns=predicate_columns,
        join_columns=join_columns,
        grouping_columns=grouping_columns,
        ordering_columns=ordering_columns,
        unresolved_columns=tuple(sorted(unresolved_sql_columns)),
        observed_cost_ms=_observed_ms(record),
        result_digest=str(
            _first(record, ("result_digest", "answer_digest", "output_digest"), "")
        ),
        sql_fingerprint=sql_fingerprint,
        validated=_validated(record),
        analytical_evidence=bool(record.get("analytical_evidence", False)),
        provenance=tuple(
            sorted(
                {
                    str(item)
                    for item in _items(
                        _first(record, ("trace_id", "obs_id", "provenance"), [])
                    )
                    if str(item)
                }
            )
        ),
        request_keys=(request_key,),
    )


def build_data_access_footprints(
    records: Iterable[Record],
    *,
    benchmark: str = "workload",
    dialect: str = "duckdb",
    known_relations: Iterable[str] = (),
    validated_only: bool = True,
) -> Tuple[DataAccessFootprint, ...]:
    """Compile a finite frozen evidence window into access footprints."""

    result = []
    for position, record in enumerate(records):
        footprint = build_data_access_footprint(
            record,
            position=position,
            benchmark=benchmark,
            dialect=dialect,
            known_relations=known_relations,
        )
        if validated_only and not footprint.validated:
            continue
        result.append(footprint)
    return tuple(result)


def aggregate_data_access_footprints(
    footprints: Iterable[DataAccessFootprint],
) -> Tuple[DataAccessFootprint, ...]:
    """Aggregate repeated footprints while preserving measured frequency/cost."""

    groups: Dict[Tuple[Any, ...], List[DataAccessFootprint]] = {}
    for footprint in footprints:
        groups.setdefault(footprint.canonical_key(), []).append(footprint)

    result = []
    for key in sorted(groups, key=repr):
        members = groups[key]
        frequency = sum(item.frequency for item in members)
        weighted_ms = sum(
            item.observed_cost_ms * item.frequency for item in members
        )
        first = members[0]
        identity = {
            "canonical_key": repr(key),
            "members": sorted(item.unit_id for item in members),
        }
        result.append(
            DataAccessFootprint(
                unit_id=_stable_id("dug:", identity),
                request_key=_stable_id(
                    "aggregate:",
                    sorted(
                        {
                            request_key
                            for item in members
                            for request_key in item.member_request_keys
                        }
                    ),
                ),
                database=first.database,
                execution_mode=first.execution_mode,
                accesses=first.accesses,
                operation_shape=first.operation_shape,
                result_grain=first.result_grain,
                frequency=frequency,
                waypoint_id=first.waypoint_id,
                predicate_columns=first.predicate_columns,
                join_columns=first.join_columns,
                grouping_columns=first.grouping_columns,
                ordering_columns=first.ordering_columns,
                unresolved_columns=tuple(
                    sorted(
                        {
                            column
                            for item in members
                            for column in item.unresolved_columns
                        }
                    )
                ),
                observed_cost_ms=weighted_ms / max(1, frequency),
                result_digest=(
                    first.result_digest
                    if len({item.result_digest for item in members}) == 1
                    else ""
                ),
                sql_fingerprint=(
                    first.sql_fingerprint
                    if len({item.sql_fingerprint for item in members}) == 1
                    else ""
                ),
                validated=all(item.validated for item in members),
                analytical_evidence=any(item.analytical_evidence for item in members),
                provenance=tuple(
                    sorted(
                        {
                            provenance
                            for item in members
                            for provenance in item.provenance
                        }
                    )
                ),
                request_keys=tuple(
                    sorted(
                        {
                            request_key
                            for item in members
                            for request_key in item.member_request_keys
                        }
                    )
                ),
            )
        )
    return tuple(result)


__all__ = [
    "DataAccessFootprint",
    "ObjectAccess",
    "aggregate_data_access_footprints",
    "build_data_access_footprint",
    "build_data_access_footprints",
]
