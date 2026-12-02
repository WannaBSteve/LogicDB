"""SQLite serving backend used by cross-domain NL2SQL workloads."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Mapping

from .base import OperationObservation, evaluate_checks, link_schema


def _digest(columns: list[str], rows: list[tuple[Any, ...]]) -> str:
    payload = json.dumps(
        {"columns": columns, "rows": sorted(rows, key=repr)},
        sort_keys=True,
        default=str,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class SQLiteBackend:
    name = "sqlite"

    def __init__(self, database_path: str | Path) -> None:
        uri = f"file:{Path(database_path).resolve()}?mode=ro"
        self.connection = sqlite3.connect(uri, uri=True)

    @property
    def capabilities(self) -> frozenset[str]:
        return frozenset({"schema", "query"})

    def close(self) -> None:
        self.connection.close()

    def inspect_schema(self) -> Mapping[str, Any]:
        tables = {}
        names = self.connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
        for (name,) in names:
            columns = self.connection.execute(f'PRAGMA table_info("{name}")').fetchall()
            tables[name] = {
                "columns": [{"name": row[1], "type": row[2]} for row in columns]
            }
        return tables

    def execute(self, operation: str, arguments: Mapping[str, Any]) -> OperationObservation:
        if operation == "inspect":
            started = time.perf_counter()
            schema = self.inspect_schema()
            tables = tuple(str(value) for value in arguments.get("tables", ()))
            if tables:
                schema = link_schema(schema, tables=tables, top_k=len(tables))
            return OperationObservation(
                operation,
                True,
                (time.perf_counter() - started) * 1000.0,
                value=schema,
                objects=tuple(sorted(schema)),
            )
        if operation == "schema_link":
            started = time.perf_counter()
            schema = self.inspect_schema()
            linked = link_schema(
                schema,
                question=str(arguments.get("question", "")),
                tables=tuple(str(value) for value in arguments.get("tables", ())),
                top_k=int(arguments.get("top_k", 8)),
            )
            return OperationObservation(
                operation,
                True,
                (time.perf_counter() - started) * 1000.0,
                value=linked,
                objects=tuple(sorted(linked)),
            )
        if operation not in {"execute", "validate"}:
            raise KeyError(f"unsupported SQLite operation: {operation}")
        sql = str(arguments["sql"]).strip()
        if not sql.lower().startswith(("select", "with")):
            return OperationObservation(operation, False, 0.0, error="read-only SQL required")
        started = time.perf_counter()
        try:
            cursor = self.connection.execute(sql)
            rows = cursor.fetchall()
            columns = [item[0] for item in cursor.description or ()]
            requested_checks = arguments.get("checks", {})
            checks = (
                evaluate_checks(
                    columns,
                    rows,
                    requested_checks if isinstance(requested_checks, Mapping) else {},
                )
                if operation == "validate"
                else {}
            )
            return OperationObservation(
                operation,
                True,
                (time.perf_counter() - started) * 1000.0,
                value=rows,
                columns=tuple(columns),
                result_digest=_digest(columns, rows),
                check_results=checks,
                metadata={"sql": sql, "row_count": len(rows)},
            )
        except Exception as exc:
            return OperationObservation(
                operation, False, (time.perf_counter() - started) * 1000.0, error=str(exc)
            )
