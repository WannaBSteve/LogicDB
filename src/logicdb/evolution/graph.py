"""Typed evolution planning for LogicDB maintenance.

This module is deliberately independent of candidate generation.  Advisors may
propose :class:`OpenOpsAction` objects, but the runtime reconstructs workload
units, compiles action semantics, derives relations, applies hard gates, and
selects dependency-closed transitions deterministically.

Dependency and hard-mutex relations form the executable ``ActionDAG``.
Dominance, hard gates, and budgets remain separate because they have different
operational meanings.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from logicdb.evolution.workload import (
    DataAccessFootprint,
    build_data_access_footprints,
)
from logicdb.openops.actions import (
    ActionDAG,
    ActionFamily,
    DAGEdge,
    EdgeType,
    OpenOpsAction,
)

Record = Mapping[str, Any]


def _items(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _strings(value: Any) -> List[str]:
    out: List[str] = []
    for item in _items(value):
        if isinstance(item, Mapping):
            for key in ("name", "table", "column", "object", "id", "relation"):
                if item.get(key) is not None:
                    out.append(str(item[key]))
                    break
        elif item is not None:
            out.append(str(item))
    return out


def _canon_name(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = text.replace('"', "").replace("`", "")
    text = re.sub(r"\s+", "", text)
    return text


def _canon_token(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9_.:-]+", "_", text)
    return text.strip("_")


def _stable_id(prefix: str, payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return prefix + hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def _first(record: Record, keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in record and record[key] not in (None, "", [], {}):
            return record[key]
    return default


def _record_key(record: Record, source: str, position: int) -> str:
    value = _first(
        record,
        ("request_id", "query_id", "trace_id", "obs_id", "example_id", "task_id", "turn_id", "idx"),
    )
    if value is None:
        # An explicit generic id is useful, but a plan/action id is not a query id.
        value = record.get("id") if source in {"query", "sketch"} else None
    return str(value) if value is not None else "%s:%d" % (source, position)


def _walk_values(value: Any, keys: Set[str]) -> Iterable[Any]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key).lower() in keys:
                yield child
            yield from _walk_values(child, keys)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _walk_values(child, keys)


_OBJECT_KEYS = {
    "table",
    "tables",
    "referenced_table",
    "referenced_tables",
    "source_table",
    "source_tables",
    "base_table",
    "base_tables",
    "objects",
    "relations",
    "read_tables",
}


def _extract_objects(records: Sequence[Record]) -> Tuple[str, ...]:
    names: Set[str] = set()
    for record in records:
        for value in _walk_values(record, _OBJECT_KEYS):
            for name in _strings(value):
                name = _canon_name(name)
                if name:
                    names.add(name)
        sql = str(_first(record, ("sql", "query_sql", "statement"), ""))
        for match in re.finditer(r"\b(?:from|join)\s+([a-zA-Z_][\w.$]*)", sql, re.I):
            names.add(_canon_name(match.group(1)))
    return tuple(sorted(names))


def _extract_database(records: Sequence[Record]) -> str:
    for record in records:
        value = _first(record, ("database", "database_id", "db_id", "db", "catalog"))
        if value is not None:
            return _canon_name(value)
    return "unknown"


def _extract_shape(records: Sequence[Record]) -> Tuple[str, ...]:
    shape: Set[str] = set()
    for record in records:
        if bool(record.get("aggregate_like", False)):
            shape.add("aggregate")
        for value in _walk_values(record, {"operation", "operations", "operators", "op", "shape"}):
            for item in _strings(value):
                token = _canon_token(item)
                if token:
                    shape.add(token)
        text = " ".join(
            str(_first(record, (key,), ""))
            for key in ("sql", "query_sql", "code", "python", "statement")
        ).lower()
        tests = (
            ("join", r"\bjoin\b"),
            ("filter", r"\bwhere\b|\bfilter\s*\("),
            ("aggregate", r"\bgroup\s+by\b|\b(count|sum|avg|min|max)\s*\("),
            ("order", r"\border\s+by\b|\.sort_values\s*\("),
            ("window", r"\bover\s*\("),
            ("code", r"\b(pandas|dataframe|groupby|merge)\b"),
        )
        for token, pattern in tests:
            if re.search(pattern, text, re.I):
                shape.add(token)
    return tuple(sorted(shape or {"inspect"}))


def _extract_grain(records: Sequence[Record]) -> str:
    for record in records:
        for value in _walk_values(
            record,
            {"result_grain", "grain", "grouping_grain", "answer_grain", "output_grain"},
        ):
            if value not in (None, "", [], {}):
                if isinstance(value, (list, tuple, set)):
                    return "+".join(sorted(_canon_name(x) for x in value if _canon_name(x)))
                return _canon_name(value)
        sql = str(_first(record, ("sql", "query_sql", "statement"), ""))
        match = re.search(r"\bgroup\s+by\s+(.+?)(?:\border\s+by\b|\blimit\b|$)", sql, re.I | re.S)
        if match:
            cols = [_canon_name(x.split()[0]) for x in match.group(1).split(",")]
            cols = sorted(x for x in cols if x)
            if cols:
                return "+".join(cols)
    return "unspecified"


def _extract_columns(records: Sequence[Record], keys: Set[str]) -> Tuple[str, ...]:
    columns: Set[str] = set()
    for record in records:
        for value in _walk_values(record, keys):
            columns.update(_canon_name(x) for x in _strings(value) if _canon_name(x))
    return tuple(sorted(columns))


@dataclass(frozen=True)
class CanonicalWorkloadUnit:
    """Deterministic workload unit assembled from one or more observations."""

    unit_id: str
    database: str
    objects: Tuple[str, ...]
    operation_shape: Tuple[str, ...]
    result_grain: str
    frequency: int
    request_keys: Tuple[str, ...]
    intent_labels: Tuple[str, ...] = ()
    predicate_columns: Tuple[str, ...] = ()
    join_columns: Tuple[str, ...] = ()
    grouping_columns: Tuple[str, ...] = ()
    ordering_columns: Tuple[str, ...] = ()
    sketch_waypoints: Tuple[str, ...] = ()
    checks: Tuple[str, ...] = ()
    repairs: Tuple[str, ...] = ()
    repeated_intermediates: Tuple[str, ...] = ()
    relation_uses: int = 0
    relation_payoff_ms: float = 0.0
    observed_cost_ms: float = 0.0

    def canonical_key(self) -> Tuple[Any, ...]:
        return (self.database, self.objects, self.operation_shape, self.result_grain)

    def to_dict(self) -> Dict[str, Any]:
        return {
            name: list(value) if isinstance(value, tuple) else value
            for name, value in self.__dict__.items()
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CanonicalWorkloadUnit":
        tuple_fields = {
            "objects",
            "operation_shape",
            "request_keys",
            "intent_labels",
            "predicate_columns",
            "join_columns",
            "grouping_columns",
            "ordering_columns",
            "sketch_waypoints",
            "checks",
            "repairs",
            "repeated_intermediates",
        }
        values = dict(payload)
        for name in tuple_fields:
            values[name] = tuple(str(value) for value in values.get(name, ()))
        return cls(**values)


@dataclass
class TrajectoryAugmentedWorkloadProfile:
    units: Dict[str, CanonicalWorkloadUnit]
    record_counts: Dict[str, int]
    data_access_footprints: Dict[str, DataAccessFootprint] = field(
        default_factory=dict
    )

    @property
    def total_requests(self) -> int:
        return sum(unit.frequency for unit in self.units.values())

    def ordered_units(self) -> List[CanonicalWorkloadUnit]:
        return [self.units[key] for key in sorted(self.units)]

    def ordered_footprints(self) -> List[DataAccessFootprint]:
        return [
            self.data_access_footprints[key]
            for key in sorted(self.data_access_footprints)
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "units": [unit.to_dict() for unit in self.ordered_units()],
            "record_counts": {
                str(key): int(value)
                for key, value in sorted(self.record_counts.items())
            },
            "data_access_footprints": [
                footprint.to_dict() for footprint in self.ordered_footprints()
            ],
        }

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, Any]
    ) -> "TrajectoryAugmentedWorkloadProfile":
        units = [
            CanonicalWorkloadUnit.from_dict(value)
            for value in payload.get("units", ())
            if isinstance(value, Mapping)
        ]
        footprints = [
            DataAccessFootprint.from_dict(value)
            for value in payload.get("data_access_footprints", ())
            if isinstance(value, Mapping)
        ]
        return cls(
            units={unit.unit_id: unit for unit in units},
            record_counts={
                str(key): int(value)
                for key, value in dict(payload.get("record_counts", {})).items()
            },
            data_access_footprints={
                footprint.unit_id: footprint for footprint in footprints
            },
        )

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )

    @classmethod
    def from_json(cls, payload: str) -> "TrajectoryAugmentedWorkloadProfile":
        decoded = json.loads(payload)
        if not isinstance(decoded, Mapping):
            raise ValueError("workload profile JSON must encode an object")
        return cls.from_dict(decoded)

    def save_json(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_text(self.to_json() + "\n", encoding="ascii")
        temporary.replace(destination)

    @classmethod
    def load_json(
        cls, path: str | Path
    ) -> "TrajectoryAugmentedWorkloadProfile":
        return cls.from_json(Path(path).read_text(encoding="ascii"))


def _record_validation(record: Record) -> Optional[bool]:
    if "validated" in record:
        return bool(record["validated"])
    if "ok" in record:
        return bool(record["ok"])
    status = str(
        _first(record, ("validation_status", "result_status", "status"), "")
    ).strip().lower()
    if status in {"passed", "valid", "verified", "success", "ok"}:
        return True
    if status in {"failed", "error", "invalid", "mismatch", "rolled_back"}:
        return False
    return None


def _merge_footprint_bundle(
    request_key: str,
    tagged_records: Sequence[Tuple[str, Record]],
) -> Optional[Dict[str, Any]]:
    """Join access description and measured execution evidence for one unit."""

    successful_observations = [
        (source, record)
        for source, record in tagged_records
        if _record_validation(record) is True
        and (
            source in {"trajectory", "relation"}
            or bool(
                _first(
                    record,
                    ("result_digest", "answer_digest", "output_digest"),
                    "",
                )
            )
        )
    ]
    if not successful_observations:
        return None

    merged: Dict[str, Any] = {"request_id": request_key}
    provenance: Set[str] = set()
    for source, record in tagged_records:
        validity = _record_validation(record)
        if source in {"trajectory", "relation"} and validity is not True:
            continue
        for key, value in record.items():
            if value in (None, "", [], {}):
                continue
            if (
                key in merged
                and isinstance(merged[key], list)
                and isinstance(value, (list, tuple, set))
            ):
                merged[key] = list(merged[key]) + list(value)
            elif (
                key in merged
                and isinstance(merged[key], Mapping)
                and isinstance(value, Mapping)
            ):
                nested = dict(merged[key])
                nested.update(value)
                merged[key] = nested
            else:
                merged[key] = value
        provenance.update(
            str(value)
            for value in _items(
                _first(record, ("trace_id", "obs_id", "provenance"), [])
            )
            if str(value)
        )
    merged["request_id"] = request_key
    merged["validated"] = True
    if provenance:
        merged["provenance"] = sorted(provenance)
    return merged


def build_trajectory_augmented_workload_profile(
    *,
    query_records: Iterable[Record] = (),
    sketch_records: Iterable[Record] = (),
    plan_records: Iterable[Record] = (),
    trajectory_records: Iterable[Record] = (),
    relation_use_records: Iterable[Record] = (),
    relation_payoff_records: Optional[Iterable[Record]] = None,
    known_relations: Iterable[str] = (),
) -> TrajectoryAugmentedWorkloadProfile:
    """Construct canonical workload units from executable evidence.

    Records are joined by a request/query/trace key when one is present.  The
    unit identity follows the executed data boundary, while free-form intent
    labels remain descriptive metadata.
    """

    relations = list(relation_use_records)
    if relation_payoff_records is not None:
        relations.extend(relation_payoff_records)
    sources = {
        "query": list(query_records),
        "sketch": list(sketch_records),
        "plan": list(plan_records),
        "trajectory": list(trajectory_records),
        "relation": relations,
    }
    bundles: Dict[str, List[Tuple[str, Record]]] = defaultdict(list)
    for source, records in sources.items():
        for position, raw in enumerate(records):
            record = _mapping(raw)
            bundles[_record_key(record, source, position)].append((source, record))

    aggregate: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for request_key in sorted(bundles):
        tagged = bundles[request_key]
        records = [record for _, record in tagged]
        database = _extract_database(records)
        objects = _extract_objects(records)
        shape = _extract_shape(records)
        grain = _extract_grain(records)
        canonical_key = (database, objects, shape, grain)
        row = aggregate.setdefault(
            canonical_key,
            {
                "request_keys": set(),
                "labels": set(),
                "predicates": set(),
                "joins": set(),
                "groups": set(),
                "orders": set(),
                "waypoints": set(),
                "checks": set(),
                "repairs": set(),
                "intermediates": set(),
                "relation_uses": 0,
                "relation_payoff_ms": 0.0,
                "observed_cost_ms": 0.0,
            },
        )
        row["request_keys"].add(request_key)
        for record in records:
            for label in _strings(_first(record, ("intent_label", "intent", "question", "nlq"), [])):
                if label.strip():
                    row["labels"].add(label.strip())
            row["predicates"].update(
                _extract_columns([record], {"predicate_columns", "filter_columns", "where_columns"})
            )
            row["joins"].update(_extract_columns([record], {"join_columns", "join_keys"}))
            row["groups"].update(_extract_columns([record], {"grouping_columns", "group_by"}))
            row["orders"].update(_extract_columns([record], {"ordering_columns", "order_by"}))
            row["waypoints"].update(_strings(_first(record, ("waypoints", "analytical_waypoints"), [])))
            row["checks"].update(_strings(_first(record, ("checks", "validation_checks"), [])))
            row["repairs"].update(
                _strings(
                    _first(
                        record,
                        (
                            "repair",
                            "repairs",
                            "repair_label",
                            "repair_labels",
                            "validation_issues",
                            "bottleneck_class",
                        ),
                        [],
                    )
                )
            )
            row["intermediates"].update(
                _strings(
                    _first(
                        record,
                        ("intermediate", "intermediates", "repeated_intermediates", "validated_intermediates"),
                        [],
                    )
                )
            )
            if any(key in record for key in ("relation", "relation_id", "relation_name", "relation_used")):
                used = record.get("relation_used", True)
                row["relation_uses"] += int(bool(used))
            for key in ("relation_payoff_ms", "payoff_ms", "latency_saved_ms"):
                try:
                    row["relation_payoff_ms"] += float(record.get(key, 0.0) or 0.0)
                    break
                except (TypeError, ValueError):
                    continue
            for key in ("observed_cost_ms", "latency_ms", "execution_ms", "runtime_ms"):
                try:
                    row["observed_cost_ms"] += float(record.get(key, 0.0) or 0.0)
                    break
                except (TypeError, ValueError):
                    continue
            if "latency_seconds" in record and not any(
                key in record for key in ("observed_cost_ms", "latency_ms", "execution_ms", "runtime_ms")
            ):
                try:
                    row["observed_cost_ms"] += 1000.0 * float(record.get("latency_seconds", 0.0) or 0.0)
                except (TypeError, ValueError):
                    pass

    units: Dict[str, CanonicalWorkloadUnit] = {}
    for key in sorted(aggregate):
        database, objects, shape, grain = key
        row = aggregate[key]
        unit_id = _stable_id("wu_", key)
        units[unit_id] = CanonicalWorkloadUnit(
            unit_id=unit_id,
            database=database,
            objects=objects,
            operation_shape=shape,
            result_grain=grain,
            frequency=len(row["request_keys"]),
            request_keys=tuple(sorted(row["request_keys"])),
            intent_labels=tuple(sorted(row["labels"])),
            predicate_columns=tuple(sorted(row["predicates"])),
            join_columns=tuple(sorted(row["joins"])),
            grouping_columns=tuple(sorted(row["groups"])),
            ordering_columns=tuple(sorted(row["orders"])),
            sketch_waypoints=tuple(sorted(row["waypoints"])),
            checks=tuple(sorted(row["checks"])),
            repairs=tuple(sorted(row["repairs"])),
            repeated_intermediates=tuple(sorted(row["intermediates"])),
            relation_uses=int(row["relation_uses"]),
            relation_payoff_ms=float(row["relation_payoff_ms"]),
            observed_cost_ms=float(row["observed_cost_ms"]),
        )
    footprints: Dict[str, DataAccessFootprint] = {}
    for request_key in sorted(bundles):
        merged = _merge_footprint_bundle(request_key, bundles[request_key])
        if merged is None:
            continue
        built = build_data_access_footprints(
            [merged],
            benchmark="trajectory",
            known_relations=known_relations,
            validated_only=True,
        )
        if built and built[0].accesses:
            footprints[built[0].unit_id] = built[0]
    return TrajectoryAugmentedWorkloadProfile(
        units=units,
        record_counts={source: len(records) for source, records in sources.items()},
        data_access_footprints=footprints,
    )


@dataclass(frozen=True)
class AdvisorProjection:
    advisor: str
    units: Tuple[Dict[str, Any], ...]


def project_advisor_views(
    profile: TrajectoryAugmentedWorkloadProfile,
    catalog: Optional[Record] = None,
    runtime_state: Optional[Record] = None,
) -> Dict[str, AdvisorProjection]:
    """Project only the evidence relevant to each specialized advisor."""

    catalog = dict(catalog or {})
    runtime = dict(runtime_state or {})
    views: Dict[str, List[Dict[str, Any]]] = {
        "schema_layout": [],
        "index": [],
        "reusable_computation": [],
    }
    footprints_by_request: Dict[str, List[DataAccessFootprint]] = defaultdict(list)
    for footprint in profile.ordered_footprints():
        for request_key in footprint.member_request_keys:
            footprints_by_request[request_key].append(footprint)
    for unit in profile.ordered_units():
        unit_footprints = [
            footprint
            for request_key in unit.request_keys
            for footprint in footprints_by_request.get(request_key, ())
        ]
        common = {
            "unit_id": unit.unit_id,
            "database": unit.database,
            "objects": unit.objects,
            "frequency": unit.frequency,
            "operation_shape": unit.operation_shape,
            "result_grain": unit.result_grain,
            "execution_modes": tuple(
                sorted({footprint.execution_mode for footprint in unit_footprints})
            ),
            "data_access_objects": tuple(
                sorted(
                    {
                        access.object_name
                        for footprint in unit_footprints
                        for access in footprint.accesses
                    }
                )
            ),
            "base_access_objects": tuple(
                sorted(
                    {
                        access.object_name
                        for footprint in unit_footprints
                        for access in footprint.accesses
                        if access.source_kind == "base"
                    }
                )
            ),
            "reusable_computation_access_objects": tuple(
                sorted(
                    {
                        access.object_name
                        for footprint in unit_footprints
                        for access in footprint.accesses
                        if access.source_kind == "reusable_computation"
                    }
                )
            ),
            "data_accesses": tuple(
                {
                    "object": object_name,
                    "source": source_kind,
                    "kind": access_kind,
                    "columns": columns,
                    "pushdown_capable": pushdown_capable,
                }
                for (
                    object_name,
                    source_kind,
                    access_kind,
                    columns,
                    pushdown_capable,
                ) in sorted(
                    {
                        (
                            access.object_name,
                            access.source_kind,
                            access.access_kind,
                            access.columns,
                            access.pushdown_capable,
                        )
                        for footprint in unit_footprints
                        for access in footprint.accesses
                    },
                    key=repr,
                )
            ),
            "unresolved_access_columns": tuple(
                sorted(
                    {
                        column
                        for footprint in unit_footprints
                        for column in footprint.unresolved_columns
                    }
                )
            ),
        }
        views["schema_layout"].append(
            dict(
                common,
                join_columns=unit.join_columns,
                repairs=unit.repairs,
                observed_cost_ms=unit.observed_cost_ms,
                schema_profiles=catalog.get("data_profiles", catalog.get("profiles", {})),
                current_layouts=catalog.get("layouts", {}),
            )
        )
        views["index"].append(
            dict(
                common,
                predicate_columns=unit.predicate_columns,
                join_columns=unit.join_columns,
                grouping_columns=unit.grouping_columns,
                ordering_columns=unit.ordering_columns,
                existing_indexes=catalog.get("indexes", {}),
                statistics=catalog.get("statistics", catalog.get("stats", {})),
            )
        )
        views["reusable_computation"].append(
            dict(
                common,
                sketch_waypoints=unit.sketch_waypoints,
                checks=unit.checks,
                repeated_intermediates=unit.repeated_intermediates,
                relation_uses=unit.relation_uses,
                relation_payoff_ms=unit.relation_payoff_ms,
                existing_relations=catalog.get("reusable_computations", {}),
            )
        )
    for rows in views.values():
        for row in rows:
            row["resource_pressure"] = runtime.get("runtime_pressure", runtime.get("pressure", {}))
    return {
        name: AdvisorProjection(advisor=name, units=tuple(rows))
        for name, rows in views.items()
    }


def _fact(kind: str, name: Any) -> str:
    return "%s:%s" % (_canon_token(kind), _canon_name(name))


def _metadata_semantics(action: OpenOpsAction) -> Mapping[str, Any]:
    nested = action.metadata.get("action_semantics")
    return nested if isinstance(nested, Mapping) else action.metadata


def _catalog_facts(catalog: Record) -> Set[str]:
    facts: Set[str] = {_canon_token(x) for x in _strings(catalog.get("facts")) if _canon_token(x)}
    for key, kind in (
        ("tables", "table"),
        ("reusable_computations", "reusable_computation"),
        ("indexes", "index"),
    ):
        value = catalog.get(key, {})
        names = value.keys() if isinstance(value, Mapping) else _strings(value)
        facts.update(_fact(kind, name) for name in names)
    layouts = catalog.get("layouts", {})
    if isinstance(layouts, Mapping):
        for table, value in layouts.items():
            facts.add(_fact("layout", "%s:%s" % (table, value)))
    return facts


def _source_objects(action: OpenOpsAction) -> Set[str]:
    sources: Set[str] = set()
    for container in (action.arguments, action.metadata):
        for key in (
            "table",
            "sources",
            "source_tables",
            "base_tables",
            "query_tables",
            "referenced_tables",
            "tables",
        ):
            sources.update(_canon_name(x) for x in _strings(container.get(key)) if _canon_name(x))
    return sources


def _operation(action: OpenOpsAction) -> str:
    return _canon_token(action.operation_name()).replace(".", "_")


def _target(action: OpenOpsAction) -> str:
    for key in ("name", "reusable_computation", "index", "table", "target"):
        if action.arguments.get(key) not in (None, ""):
            return _canon_name(action.arguments[key])
    return _canon_name(action.target)


def _physical_identity(action: OpenOpsAction) -> str:
    """Return the runtime-owned namespace slot written by an action.

    Physical identity is narrower than logical coverage. Two proposals may
    help different requests yet create the same catalog object, so the compiler
    treats them as alternatives.
    """

    op = _operation(action)
    if op == "create_artifact":
        return _fact(
            "relation_slot",
            _first(action.arguments, ("name", "reusable_computation"), action.target),
        )
    if "build_index" in op or op == "index_build":
        name = _first(action.arguments, ("index_name", "name"), action.action_id)
        return _fact("index_slot", name)
    return ""


def _definition_signature(action: OpenOpsAction) -> str:
    payload = {
        "family": action.family.value,
        "operation": _operation(action),
        "target": _target(action),
        "arguments": action.arguments,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode(
            "utf-8"
        )
    ).hexdigest()


def _index_target(action: OpenOpsAction, known_relations: Set[str]) -> Tuple[str, str]:
    reusable_computation = _first(action.arguments, ("reusable_computation",))
    if reusable_computation is not None:
        return "reusable_computation", _canon_name(reusable_computation)
    target_type = _canon_token(_first(action.arguments, ("target_type", "object_type"), ""))
    target = _canon_name(_first(action.arguments, ("table", "target", "relation"), action.target))
    if target.startswith("reusable_computation:"):
        return "reusable_computation", target.split(":", 1)[1]
    if target_type in {"reusable_computation", "view", "materialized_view", "mv"} or target in known_relations:
        return "reusable_computation", target
    return "table", target


def _resource_map(action: OpenOpsAction) -> Dict[str, float]:
    return {
        "apply_ms": max(0.0, float(action.estimated_apply_ms)),
        "storage_mb": max(0.0, float(action.estimated_storage_mb)),
        "cpu_ms": max(0.0, float(action.estimated_cpu_ms)),
        "io_mb": max(0.0, float(action.estimated_io_mb)),
        "memory_mb": max(0.0, float(action.estimated_memory_mb)),
        "pressure_ms": max(0.0, float(action.estimated_pressure_ms)),
    }


@dataclass(frozen=True)
class ActionSemantics:
    action_id: str
    requires: frozenset = frozenset()
    creates: frozenset = frozenset()
    invalidates: frozenset = frozenset()
    writes: frozenset = frozenset()
    exclusive_slots: Tuple[Tuple[str, str], ...] = ()
    coverage: frozenset = frozenset()
    resources: Tuple[Tuple[str, float], ...] = ()
    schema_epoch: Optional[int] = None

    def resource_dict(self) -> Dict[str, float]:
        return dict(self.resources)


def infer_action_semantics(
    action: OpenOpsAction,
    current_catalog: Optional[Record] = None,
    known_relations: Iterable[str] = (),
) -> ActionSemantics:
    """Compile an OpenOps action into typed facts.

    The compiler derives dependencies and conflicts from operation semantics,
    catalog state, and runtime constraints. Advisor labels do not create graph
    edges.
    """

    known_reusable_computation_set = {_canon_name(x) for x in known_relations}
    metadata = _metadata_semantics(action)
    op = _operation(action)
    target = _target(action)
    requires: Set[str] = set()
    creates: Set[str] = set()
    invalidates: Set[str] = set()
    writes: Set[str] = set()
    slots: Dict[str, str] = {}

    for item in _strings(metadata.get("requires")):
        requires.add(_canon_token(item))
    for item in _strings(metadata.get("creates")):
        creates.add(_canon_token(item))
    for item in _strings(metadata.get("invalidates")):
        invalidates.add(_canon_token(item))
    for item in _strings(metadata.get("writes")):
        writes.add(_canon_token(item))
    raw_slots = metadata.get("exclusive_slots", {})
    if isinstance(raw_slots, Mapping):
        slots.update({_canon_token(k): _canon_token(v) for k, v in raw_slots.items()})
    else:
        for item in _strings(raw_slots):
            if "=" in item:
                key, value = item.split("=", 1)
                slots[_canon_token(key)] = _canon_token(value)

    if op == "create_artifact":
        name = _canon_name(_first(action.arguments, ("name", "reusable_computation"), action.target))
        if name.startswith("reusable_computation:"):
            name = name.split(":", 1)[1]
        creates.add(_fact("reusable_computation", name))
        writes.add(_fact("reusable_computation", name))
        requires.update(_fact("table", source) for source in _source_objects(action))
    elif "refresh_reusable_computation" in op or "refresh_materialized" in op:
        name = _canon_name(_first(action.arguments, ("name", "reusable_computation"), target))
        requires.add(_fact("reusable_computation", name))
        writes.add(_fact("reusable_computation", name))
    elif op == "drop_artifact" or "drop_reusable_computation" in op or (
        op.startswith("drop") and "reusable_computation" in op
    ):
        name = _canon_name(_first(action.arguments, ("name", "reusable_computation"), target))
        invalidates.add(_fact("reusable_computation", name))
        writes.add(_fact("reusable_computation", name))
    elif "build_index" in op or op == "index_build":
        kind, name = _index_target(action, known_reusable_computation_set)
        requires.add(_fact(kind, name))
        keys = tuple(_canon_name(x) for x in _strings(_first(action.arguments, ("keys", "columns"), ())))
        index_name = _canon_name(_first(action.arguments, ("index_name", "name"), "+".join(keys)))
        creates.add(_fact("index", "%s:%s:%s" % (kind, name, index_name or "+".join(keys))))
        writes.add(_fact(kind, name))
    elif "drop_index" in op or op == "index_drop":
        name = _canon_name(_first(action.arguments, ("index_name", "name"), target))
        invalidates.add(_fact("index", name))
        writes.add(_fact("index", name))
    elif "reorganize_layout" in op or "set_layout" in op or "cluster" in op:
        table = _canon_name(_first(action.arguments, ("table",), target))
        layout = _canon_token(
            _first(action.arguments, ("layout", "spec", "strategy", "mode", "op"), action.action_id)
        )
        requires.add(_fact("table", table))
        creates.add(_fact("layout", "%s:%s" % (table, layout)))
        writes.add(_fact("table", table))
        slots[_fact("primary_layout", table)] = layout
    elif op == "ingest":
        table = _canon_name(_first(action.arguments, ("table",), target))
        creates.add(_fact("table", table))
        writes.add(_fact("table", table))
    elif op.startswith("drop"):
        kind = _canon_token(_first(action.arguments, ("object_type", "target_type", "kind"), "object"))
        name = _canon_name(_first(action.arguments, ("name", "object", "target"), target))
        invalidates.add(_fact(kind, name))
        writes.add(_fact(kind, name))
    elif action.family == ActionFamily.SCHEMA and target:
        writes.add(_fact("table", target))

    coverage = set(_canon_token(x) for x in _strings(metadata.get("coverage")) if _canon_token(x))
    coverage.update(
        _canon_token(x)
        for x in _strings(action.metadata.get("workload_units"))
        if _canon_token(x)
    )
    return ActionSemantics(
        action_id=action.action_id,
        requires=frozenset(sorted(requires)),
        creates=frozenset(sorted(creates)),
        invalidates=frozenset(sorted(invalidates)),
        writes=frozenset(sorted(writes)),
        exclusive_slots=tuple(sorted(slots.items())),
        coverage=frozenset(sorted(coverage)),
        resources=tuple(sorted(_resource_map(action).items())),
        schema_epoch=action.schema_epoch,
    )


@dataclass(frozen=True)
class TypedRelation:
    src: str
    dst: str
    relation: str
    reason: str


@dataclass(frozen=True)
class FactRequirement:
    """One action requirement that may be supplied by alternative actions."""

    action_id: str
    fact: str
    providers: Tuple[str, ...]


@dataclass
class EvolutionPlan:
    actions: Dict[str, OpenOpsAction]
    semantics: Dict[str, ActionSemantics]
    dependencies: Tuple[TypedRelation, ...] = ()
    atomic_cohorts: Tuple[TypedRelation, ...] = ()
    staging_precedence: Tuple[TypedRelation, ...] = ()
    hard_mutex: Tuple[TypedRelation, ...] = ()
    substitutions: Tuple[TypedRelation, ...] = ()
    dominance: Tuple[TypedRelation, ...] = ()
    gate_failures: Dict[str, str] = field(default_factory=dict)
    budget_use: Dict[str, Dict[str, float]] = field(default_factory=dict)
    current_facts: Set[str] = field(default_factory=set)
    realization_capabilities: Dict[str, bool] = field(default_factory=dict)
    fact_requirements: Tuple[FactRequirement, ...] = ()

    def to_action_dag(self, include_gated: bool = True) -> ActionDAG:
        """Convert executable dependency and conflict relations to a DAG."""

        dag = ActionDAG()
        for action_id in sorted(self.actions):
            if include_gated or action_id not in self.gate_failures:
                dag.add_node(self.actions[action_id])
        for relation in self.dependencies:
            if relation.src in dag.nodes and relation.dst in dag.nodes:
                dag.add_edge(
                    DAGEdge(
                        src=relation.src,
                        dst=relation.dst,
                        edge_type=EdgeType.DEPENDS_ON,
                        reason=relation.reason,
                    )
                )
        for relation in self.hard_mutex:
            if relation.src in dag.nodes and relation.dst in dag.nodes:
                dag.add_edge(
                    DAGEdge(
                        src=relation.src,
                        dst=relation.dst,
                        edge_type=EdgeType.CONFLICTS_WITH,
                        reason=relation.reason,
                    )
                )
        return dag

    def executable_inputs(self) -> Tuple[ActionDAG, Dict[str, str]]:
        """Return the admitted DAG and actions rejected by hard gates."""

        return self.to_action_dag(include_gated=False), dict(self.gate_failures)


def _net(action: OpenOpsAction) -> float:
    return float(action.conservative_net_ms())


_ADMISSION_EVIDENCE_TOKENS = {
    "measured",
    "before_after",
    "runtime",
    "probe",
    "bounded_probe",
    "planner",
    "explain",
    "what_if",
    "whatif",
    "cost_gate",
}


def benefit_evidence_kind(action: OpenOpsAction) -> str:
    """Classify whether a positive estimate has runtime-checkable evidence."""

    raw = " ".join(
        str(action.metadata.get(key, "") or "")
        for key in ("benefit_status", "benefit_source", "estimate_source", "proposal_source")
    ).strip().lower()
    tokens = set(re.findall(r"[a-z0-9_]+", raw))
    if any(token in raw or token in tokens for token in _ADMISSION_EVIDENCE_TOKENS):
        return "evidence_backed"
    if any(token in raw for token in ("structural", "support", "heuristic", "llm")):
        return "structural_only"
    return "unspecified"


def _dominates(
    left: OpenOpsAction,
    left_sem: ActionSemantics,
    right: OpenOpsAction,
    right_sem: ActionSemantics,
) -> bool:
    if not left_sem.coverage or left_sem.coverage != right_sem.coverage:
        return False
    if left.family != right.family:
        return False
    if left_sem.writes != right_sem.writes:
        return False
    if not left_sem.creates.issuperset(right_sem.creates):
        return False
    left_res = left_sem.resource_dict()
    right_res = right_sem.resource_dict()
    no_more_resource = all(left_res.get(key, 0.0) <= right_res.get(key, 0.0) for key in right_res)
    return no_more_resource and _net(left) >= _net(right) and (
        _net(left) > _net(right) or left_res != right_res or left_sem.creates != right_sem.creates
    )


def build_evolution_plan(
    candidates: Iterable[OpenOpsAction],
    *,
    current_catalog: Optional[Record] = None,
    runtime_state: Optional[Record] = None,
    realization_capabilities: Optional[Mapping[str, bool]] = None,
) -> EvolutionPlan:
    """Compile candidates and deterministically derive typed plan relations."""

    actions = {action.action_id: action for action in candidates}
    catalog = dict(current_catalog or {})
    runtime = dict(runtime_state or {})
    capabilities = {
        "layout_private_incarnation": False,
        "layout_single_incarnation": False,
        "index_on_layout": False,
        "artifact_on_layout": False,
        "index_private_namespace": False,
    }
    capabilities.update(
        {str(key): bool(value) for key, value in dict(realization_capabilities or {}).items()}
    )
    candidate_reusable_computations: Set[str] = set()
    for action in actions.values():
        op = _operation(action)
        if op == "create_artifact":
            name = _canon_name(_first(action.arguments, ("name", "reusable_computation"), action.target))
            if name.startswith("reusable_computation:"):
                name = name.split(":", 1)[1]
            candidate_reusable_computations.add(name)
    semantics = {
        action_id: infer_action_semantics(action, catalog, candidate_reusable_computations)
        for action_id, action in sorted(actions.items())
    }
    current_facts = _catalog_facts(catalog)
    creators: Dict[str, List[str]] = defaultdict(list)
    for action_id, sem in semantics.items():
        for fact in sem.creates:
            creators[fact].append(action_id)

    dependencies: Set[TypedRelation] = set()
    fact_requirements: Set[FactRequirement] = set()
    for action_id, sem in semantics.items():
        for required in sorted(sem.requires - current_facts):
            providers = sorted(
                (provider for provider in creators.get(required, []) if provider != action_id),
                key=str,
            )
            if providers:
                fact_requirements.add(
                    FactRequirement(
                        action_id=action_id,
                        fact=required,
                        providers=tuple(providers),
                    )
                )
                # A single provider becomes a dependency edge. Multiple
                # providers remain an explicit OR-choice.
                if len(providers) == 1:
                    dependencies.add(
                        TypedRelation(
                            providers[0],
                            action_id,
                            "dependency",
                            "creates_required_fact:%s" % required,
                        )
                    )

    # A physical reorganization does not make an index or reusable computation logically
    # infeasible on its own.  If both are selected, however, the dependent
    # object must be built against the reorganized incarnation.  Keep this
    # execution ordering separate from dependency closure.
    staging_precedence: Set[TypedRelation] = set()
    atomic_cohorts: Set[TypedRelation] = set()
    mutex: Set[TypedRelation] = set()
    publication_units: Dict[str, List[str]] = defaultdict(list)
    for action_id, action in actions.items():
        unit = _canon_token(_metadata_semantics(action).get("publication_unit"))
        if unit:
            publication_units[unit].append(action_id)
    for unit, members in sorted(publication_units.items()):
        for left_id, right_id in zip(sorted(members), sorted(members)[1:]):
            atomic_cohorts.add(
                TypedRelation(
                    left_id,
                    right_id,
                    "atomic_cohort",
                    "shared_publication_unit:%s" % unit,
                )
            )
    for action_id, action in actions.items():
        metadata = _metadata_semantics(action)
        for peer_id in _strings(metadata.get("atomic_with")):
            peer_id = str(peer_id)
            if peer_id not in actions or peer_id == action_id:
                continue
            left_id, right_id = sorted((action_id, peer_id))
            atomic_cohorts.add(
                TypedRelation(
                    left_id,
                    right_id,
                    "atomic_cohort",
                    "explicit_joint_publication_unit",
                )
            )
    for left_id, left in semantics.items():
        left_action = actions[left_id]
        left_op = _operation(left_action)
        is_layout = (
            "reorganize_layout" in left_op
            or "set_layout" in left_op
            or "cluster" in left_op
        )
        if not is_layout:
            continue
        written_tables = {fact for fact in left.writes if fact.startswith("table:")}
        if not written_tables:
            continue
        for right_id, right in semantics.items():
            if right_id == left_id or actions[right_id].family not in {
                ActionFamily.INDEX,
                ActionFamily.REUSABLE,
            }:
                continue
            shared = sorted(written_tables & right.requires)
            if not shared:
                continue
            right_family = actions[right_id].family
            can_bind = (
                bool(capabilities["index_on_layout"])
                if right_family == ActionFamily.INDEX
                else bool(capabilities["artifact_on_layout"])
            )
            if can_bind:
                staging_precedence.add(
                    TypedRelation(
                        left_id,
                        right_id,
                        "staging_precedence",
                        "binds_to_reorganized_incarnation:%s" % ",".join(shared),
                    )
                )
            elif right_family == ActionFamily.INDEX:
                mutex.add(
                    TypedRelation(
                        left_id,
                        right_id,
                        "hard_mutex",
                        "backend_cannot_bind_index_to_layout:%s" % ",".join(shared),
                    )
                )

    action_ids = sorted(actions)
    for i, left_id in enumerate(action_ids):
        left = semantics[left_id]
        left_identity = _physical_identity(actions[left_id])
        left_definition = _definition_signature(actions[left_id])
        left_slots = dict(left.exclusive_slots)
        for right_id in action_ids[i + 1 :]:
            right = semantics[right_id]
            right_identity = _physical_identity(actions[right_id])
            if left_identity and left_identity == right_identity:
                if left_definition != _definition_signature(actions[right_id]):
                    mutex.add(
                        TypedRelation(
                            left_id,
                            right_id,
                            "hard_mutex",
                            "competing_physical_definition:%s" % left_identity,
                        )
                    )
                # Identical definitions are canonical duplicates.  The
                # substitution relation is added below independently of
                # workload aliases, which may differ across advisors.
            invalidated = sorted(
                (left.invalidates & right.requires) | (right.invalidates & left.requires)
            )
            if invalidated:
                mutex.add(
                    TypedRelation(
                        left_id,
                        right_id,
                        "hard_mutex",
                        "invalidates_required_fact:%s" % ",".join(invalidated),
                    )
                )
                continue
            right_slots = dict(right.exclusive_slots)
            incompatible = sorted(
                slot
                for slot in set(left_slots) & set(right_slots)
                if left_slots[slot] != right_slots[slot]
            )
            if incompatible:
                mutex.add(
                    TypedRelation(
                        left_id,
                        right_id,
                        "hard_mutex",
                        "exclusive_slot:%s" % ",".join(incompatible),
                    )
                )

    substitutions: Set[TypedRelation] = set()
    dominance: Set[TypedRelation] = set()
    for i, left_id in enumerate(action_ids):
        left = semantics[left_id]
        for right_id in action_ids[i + 1 :]:
            right = semantics[right_id]
            same_physical_definition = bool(
                _physical_identity(actions[left_id])
                and _physical_identity(actions[left_id])
                == _physical_identity(actions[right_id])
                and _definition_signature(actions[left_id])
                == _definition_signature(actions[right_id])
            )
            if same_physical_definition or (
                left.coverage
                and left.coverage == right.coverage
                and actions[left_id].family == actions[right_id].family
                and left.writes == right.writes
                and left.creates == right.creates
                and _operation(actions[left_id]) == _operation(actions[right_id])
            ):
                substitutions.add(
                    TypedRelation(left_id, right_id, "substitution", "same_workload_coverage")
                )
            if _dominates(actions[left_id], left, actions[right_id], right):
                dominance.add(TypedRelation(left_id, right_id, "dominates", "capability_cost_superset"))
            elif _dominates(actions[right_id], right, actions[left_id], left):
                dominance.add(TypedRelation(right_id, left_id, "dominates", "capability_cost_superset"))

    gate_failures: Dict[str, str] = {}
    catalog_epoch = catalog.get("schema_epoch", runtime.get("schema_epoch"))
    governance = dict(_mapping(runtime.get("governance")))
    governance.update({key: value for key, value in runtime.items() if key not in {"governance"}})
    disabled = {_canon_token(x) for x in _strings(governance.get("disabled_families"))}
    allowed = {_canon_token(x) for x in _strings(governance.get("allowed_families"))}
    permissions = {_canon_token(x) for x in _strings(governance.get("permissions"))}
    require_evidence = bool(governance.get("require_evidence_backed_benefit", False))
    require_workload_coverage = bool(governance.get("require_workload_coverage", False))
    catalog_is_authoritative = any(
        key in catalog for key in ("facts", "tables", "reusable_computations", "indexes", "layouts")
    )
    for action_id, action in actions.items():
        if action.schema_epoch is not None and catalog_epoch is not None:
            if int(action.schema_epoch) != int(catalog_epoch):
                gate_failures[action_id] = "schema_epoch_mismatch"
                continue
        family = _canon_token(action.family.value)
        if family in disabled or (allowed and family not in allowed):
            gate_failures[action_id] = "family_not_allowed"
            continue
        required_permissions = {
            _canon_token(x) for x in _strings(action.metadata.get("requires_permission"))
        }
        if required_permissions - permissions:
            gate_failures[action_id] = "missing_permission:%s" % ",".join(
                sorted(required_permissions - permissions)
            )
            continue
        risk_tolerance = governance.get("risk_tolerance")
        if risk_tolerance is not None and float(action.risk_score) > float(risk_tolerance):
            gate_failures[action_id] = "risk_above_tolerance"
            continue
        if (
            require_evidence
            and action.total_proposed_gain_ms() > 0.0
            and benefit_evidence_kind(action) != "evidence_backed"
        ):
            gate_failures[action_id] = "positive_benefit_without_runtime_or_planner_evidence"
            continue
        if require_workload_coverage and not semantics[action_id].coverage:
            gate_failures[action_id] = "no_current_workload_coverage"
            continue
        min_window_benefit = governance.get("min_proposed_gain_ms")
        if min_window_benefit is not None and action.total_proposed_gain_ms() < float(min_window_benefit):
            gate_failures[action_id] = "window_benefit_below_minimum"
            continue
        if catalog_is_authoritative:
            unresolved = sorted(
                fact
                for fact in semantics[action_id].requires - current_facts
                if fact.split(":", 1)[0] in {"table", "reusable_computation", "index", "layout"}
                and not any(provider != action_id for provider in creators.get(fact, []))
            )
            if unresolved:
                gate_failures[action_id] = "missing_required_fact:%s" % ",".join(unresolved)

    return EvolutionPlan(
        actions=actions,
        semantics=semantics,
        dependencies=tuple(sorted(dependencies, key=lambda x: (x.dst, x.src, x.reason))),
        fact_requirements=tuple(
            sorted(
                fact_requirements,
                key=lambda requirement: (
                    requirement.action_id,
                    requirement.fact,
                    requirement.providers,
                ),
            )
        ),
        atomic_cohorts=tuple(
            sorted(atomic_cohorts, key=lambda x: (x.dst, x.src, x.reason))
        ),
        staging_precedence=tuple(
            sorted(staging_precedence, key=lambda x: (x.dst, x.src, x.reason))
        ),
        hard_mutex=tuple(sorted(mutex, key=lambda x: (x.src, x.dst, x.reason))),
        substitutions=tuple(sorted(substitutions, key=lambda x: (x.src, x.dst))),
        dominance=tuple(sorted(dominance, key=lambda x: (x.dst, x.src))),
        gate_failures=gate_failures,
        budget_use={action_id: semantics[action_id].resource_dict() for action_id in action_ids},
        current_facts=current_facts,
        realization_capabilities=capabilities,
    )


@dataclass
class FeasibleTransition:
    selected_ids: List[str]
    rejected_ids: Dict[str, str]
    net_benefit_ms: float
    resources_used: Dict[str, float]
    family_apply_used: Dict[str, float] = field(default_factory=dict)
    selected_closures: List[Dict[str, Any]] = field(default_factory=list)


def _budget_limit(budgets: Mapping[str, Any], resource: str) -> float:
    aliases = {
        "apply_ms": ("apply_ms", "total_apply_ms", "budget_total_ms"),
        "storage_mb": ("storage_mb", "total_storage_mb", "storage_budget_mb"),
        "cpu_ms": ("cpu_ms", "cpu_budget_ms"),
        "io_mb": ("io_mb", "io_budget_mb"),
        "memory_mb": ("memory_mb", "mem_headroom_mb"),
        "pressure_ms": ("pressure_ms", "pressure_budget_ms"),
    }
    for key in aliases[resource]:
        try:
            value = float(budgets.get(key, 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        if value > 0.0:
            return value
    return float("inf")


def select_feasible_transition(
    plan: EvolutionPlan,
    *,
    budgets: Optional[Mapping[str, Any]] = None,
) -> FeasibleTransition:
    """Select positive, dependency-closed roots under mutex and global budgets."""

    budgets = dict(budgets or {})
    rejected = dict(plan.gate_failures)
    dominated = {relation.dst: relation.src for relation in plan.dominance}
    for action_id, winner in dominated.items():
        rejected.setdefault(action_id, "dominated_by:%s" % winner)

    predecessors: Dict[str, List[str]] = defaultdict(list)
    for relation in plan.dependencies:
        predecessors[relation.dst].append(relation.src)
    joint_peers: Dict[str, Set[str]] = defaultdict(set)
    for relation in plan.atomic_cohorts:
        joint_peers[relation.src].add(relation.dst)
        joint_peers[relation.dst].add(relation.src)
    conflicts = {tuple(sorted((relation.src, relation.dst))) for relation in plan.hard_mutex}

    def reject_joint(action_id: str, reason: str) -> None:
        pending = [action_id]
        seen: Set[str] = set()
        while pending:
            member = pending.pop()
            if member in seen:
                continue
            seen.add(member)
            rejected.setdefault(member, reason)
            pending.extend(sorted(joint_peers.get(member, ()), reverse=True))

    def closure(root: str) -> Tuple[List[str], bool]:
        members: Set[str] = {root}
        frontier = [root]
        while frontier:
            action_id = frontier.pop()
            required = set(predecessors.get(action_id, ())) | joint_peers.get(
                action_id, set()
            )
            for peer_id in sorted(required):
                if peer_id not in members:
                    members.add(peer_id)
                    frontier.append(peer_id)

        ordered: List[str] = []
        visiting: Set[str] = set()
        visited: Set[str] = set()
        cycle = False

        def visit(action_id: str) -> None:
            nonlocal cycle
            if action_id in visited:
                return
            if action_id in visiting:
                cycle = True
                return
            visiting.add(action_id)
            for parent in sorted(
                parent for parent in predecessors.get(action_id, []) if parent in members
            ):
                visit(parent)
            visiting.remove(action_id)
            visited.add(action_id)
            ordered.append(action_id)

        for action_id in sorted(members):
            visit(action_id)
        return ordered, cycle

    closure_cache = {action_id: closure(action_id) for action_id in plan.actions}

    def closure_score(action_id: str) -> float:
        closed, cycle = closure_cache[action_id]
        if cycle:
            return float("-inf")
        return sum(_net(plan.actions[item]) for item in closed)

    roots = sorted(plan.actions, key=lambda action_id: (-closure_score(action_id), action_id))
    substitutes = {
        tuple(sorted((relation.src, relation.dst))) for relation in plan.substitutions
    }
    selected: List[str] = []
    selected_set: Set[str] = set()
    used = {key: 0.0 for key in ("apply_ms", "storage_mb", "cpu_ms", "io_mb", "memory_mb", "pressure_ms")}
    family_used: Dict[str, float] = defaultdict(float)
    raw_family_limits = budgets.get("family_apply_ms", budgets.get("budget_by_family_ms", {}))
    family_limits = {
        str(getattr(key, "value", key)): float(value)
        for key, value in _mapping(raw_family_limits).items()
        if float(value or 0.0) > 0.0
    }
    selected_closures: List[Dict[str, Any]] = []
    for root in roots:
        if root in selected_set or root in rejected:
            continue
        if bool(plan.actions[root].metadata.get("support_only")):
            continue
        closed, cycle = closure_cache[root]
        if cycle:
            reject_joint(root, "dependency_cycle")
            continue
        if any(action_id in rejected for action_id in closed):
            reject_joint(root, "dependency_unavailable")
            continue
        additions = [action_id for action_id in closed if action_id not in selected_set]
        prospective = selected_set | set(additions)
        if any(left in prospective and right in prospective for left, right in conflicts):
            reject_joint(root, "hard_mutex")
            continue
        if any(left in prospective and right in prospective for left, right in substitutes):
            reject_joint(root, "substitution_redundant")
            continue
        closed_net = sum(_net(plan.actions[action_id]) for action_id in additions)
        if closed_net <= 0.0:
            reject_joint(root, "non_positive_closed_utility")
            continue
        added_resources = {
            resource: sum(plan.budget_use[action_id].get(resource, 0.0) for action_id in additions)
            for resource in used
        }
        exceeded = [
            resource
            for resource in used
            if used[resource] + added_resources[resource] > _budget_limit(budgets, resource)
        ]
        if exceeded:
            reject_joint(root, "exceed_budget:%s" % ",".join(sorted(exceeded)))
            continue
        family_added: Dict[str, float] = defaultdict(float)
        for action_id in additions:
            family = plan.actions[action_id].family.value
            family_added[family] += plan.budget_use[action_id].get("apply_ms", 0.0)
        exceeded_families = sorted(
            family
            for family, amount in family_added.items()
            if family in family_limits and family_used[family] + amount > family_limits[family]
        )
        if exceeded_families:
            reject_joint(
                root,
                "exceed_family_budget:%s" % ",".join(exceeded_families),
            )
            continue
        for action_id in additions:
            selected.append(action_id)
            selected_set.add(action_id)
        for resource in used:
            used[resource] += added_resources[resource]
        for family, amount in family_added.items():
            family_used[family] += amount
        selected_closures.append(
            {
                "root_id": root,
                "added_ids": additions,
                "closed_net_ms": closed_net,
                "resources": added_resources,
            }
        )

    for action_id in plan.actions:
        if action_id not in selected_set and action_id not in rejected:
            if bool(plan.actions[action_id].metadata.get("support_only")):
                rejected[action_id] = "support_only_not_root"
            else:
                rejected[action_id] = "not_selected"
    return FeasibleTransition(
        selected_ids=selected,
        rejected_ids=rejected,
        net_benefit_ms=sum(_net(plan.actions[action_id]) for action_id in selected),
        resources_used=used,
        family_apply_used=dict(sorted(family_used.items())),
        selected_closures=selected_closures,
    )


__all__ = [
    "ActionSemantics",
    "AdvisorProjection",
    "CanonicalWorkloadUnit",
    "EvolutionPlan",
    "FactRequirement",
    "FeasibleTransition",
    "TrajectoryAugmentedWorkloadProfile",
    "TypedRelation",
    "build_evolution_plan",
    "build_trajectory_augmented_workload_profile",
    "benefit_evidence_kind",
    "infer_action_semantics",
    "project_advisor_views",
    "select_feasible_transition",
]
