"""Optional PostgreSQL serving and physical-action adapter."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Mapping

from .base import OperationObservation, evaluate_checks, link_schema
from .duckdb import quote_identifier


class PostgreSQLBackend:
    name = "postgresql"

    def __init__(self, dsn: str) -> None:
        try:
            import psycopg
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError('install LogicDB with the "postgres" extra') from exc
        self.connection = psycopg.connect(dsn)

    @property
    def capabilities(self) -> frozenset[str]:
        return frozenset({"schema", "query", "index", "reusable_computation"})

    def close(self) -> None:
        self.connection.close()

    def inspect_schema(self) -> Mapping[str, Any]:
        with self.connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT table_schema, table_name, column_name, data_type
                FROM information_schema.columns
                WHERE table_schema NOT IN ('information_schema', 'pg_catalog')
                ORDER BY table_schema, table_name, ordinal_position
                """
            )
            tables: dict[str, dict[str, Any]] = {}
            for schema, table, column, dtype in cursor.fetchall():
                name = table if schema == "public" else f"{schema}.{table}"
                tables.setdefault(name, {"columns": []})["columns"].append(
                    {"name": column, "type": dtype}
                )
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
            raise KeyError(f"unsupported PostgreSQL serving operation: {operation}")
        sql = str(arguments["sql"]).strip()
        if not sql.lower().startswith(("select", "with")):
            return OperationObservation(operation, False, 0.0, error="read-only SQL required")
        started = time.perf_counter()
        try:
            with self.connection.cursor() as cursor:
                cursor.execute(sql)
                rows = cursor.fetchall()
                columns = tuple(item.name for item in cursor.description or ())
            payload = json.dumps(sorted(rows, key=repr), default=str, separators=(",", ":"))
            checks = arguments.get("checks", {})
            check_results = (
                evaluate_checks(
                    columns, rows, checks if isinstance(checks, Mapping) else {}
                )
                if operation == "validate"
                else {}
            )
            return OperationObservation(
                operation,
                True,
                (time.perf_counter() - started) * 1000.0,
                value=rows,
                columns=columns,
                result_digest=hashlib.sha256(payload.encode()).hexdigest(),
                check_results=check_results,
                metadata={"sql": sql, "row_count": len(rows)},
            )
        except Exception as exc:
            self.connection.rollback()
            return OperationObservation(
                operation, False, (time.perf_counter() - started) * 1000.0, error=str(exc)
            )

    def apply_index(self, name: str, table: str, columns: list[str]) -> None:
        with self.connection.cursor() as cursor:
            keys = ", ".join(quote_identifier(value) for value in columns)
            cursor.execute(
                f"CREATE INDEX {quote_identifier(name)} ON {quote_identifier(table)} ({keys})"
            )
        self.connection.commit()

