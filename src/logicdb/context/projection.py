"""Bounded context projections for individual decisions."""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, Mapping

from .database import DatabaseContext
from .workload import WorkloadContext


def request_projection(
    database: DatabaseContext,
    *,
    relevant_tables: Iterable[str] = (),
    max_columns: int = 24,
) -> Dict[str, Any]:
    selected = set(relevant_tables)
    tables: Dict[str, Any] = {}
    for name, value in database.schema.items():
        if selected and name not in selected:
            continue
        if isinstance(value, Mapping):
            columns = list(value.get("columns", []))[:max_columns]
            tables[name] = {**dict(value), "columns": columns}
        else:
            tables[name] = value
    return {
        "backend": database.backend,
        "capabilities": sorted(database.capabilities),
        "schema_version": database.state.schema_version,
        "tables": tables,
        "published_objects": database.public_objects(),
    }


def advisor_projection(
    family: str,
    database: DatabaseContext,
    workload: WorkloadContext,
) -> Dict[str, Any]:
    records = workload.evolution_records()
    family_keys = {
        "schema_layout": ("objects", "join_columns", "grouping_columns", "ordering_columns"),
        "index": ("objects", "predicate_columns", "join_columns"),
        "reusable_computation": (
            "sql",
            "objects",
            "result_digest",
            "waypoint_id",
        ),
    }
    keys = family_keys.get(family, tuple())
    grouped: Dict[str, Dict[str, Any]] = {}
    for record in records:
        row = {key: record[key] for key in keys if key in record}
        signature = json.dumps(row, sort_keys=True, default=str, separators=(",", ":"))
        entry = grouped.setdefault(
            signature,
            {
                **row,
                "occurrences": 0,
                "validated_units": 0,
                "analytical_evidence_units": 0,
                "total_elapsed_ms": 0.0,
            },
        )
        entry["occurrences"] += 1
        entry["validated_units"] += int(bool(record.get("validated")))
        entry["analytical_evidence_units"] += int(
            bool(record.get("analytical_evidence"))
        )
        entry["total_elapsed_ms"] += float(record.get("elapsed_ms", 0.0) or 0.0)
    projected = []
    for signature in sorted(grouped):
        entry = grouped[signature]
        occurrences = max(1, int(entry["occurrences"]))
        entry["mean_elapsed_ms"] = entry.pop("total_elapsed_ms") / occurrences
        projected.append(entry)
    return {
        "family": family,
        "database": request_projection(database),
        "workload_profile": projected,
        "trace_summary": {
            "completed_requests": len(
                {str(record.get("request_id")) for record in records}
            ),
            "attempted_units": len(records),
            "validated_units": sum(
                int(bool(record.get("validated"))) for record in records
            ),
            "failed_units": sum(
                int(not bool(record.get("validated"))) for record in records
            ),
            "analytical_evidence_units": sum(
                int(bool(record.get("analytical_evidence"))) for record in records
            ),
        },
    }

