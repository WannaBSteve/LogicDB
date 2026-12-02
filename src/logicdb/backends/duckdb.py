"""DuckDB realization of serving operations and evolution DDL."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
import sqlglot
from sqlglot import exp

from .base import OperationObservation, evaluate_checks, link_schema

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def quote_identifier(value: str) -> str:
    if not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"invalid identifier: {value!r}")
    return f'"{value}"'


def _digest(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    canonical_rows = sorted(
        json.dumps(list(row), sort_keys=True, default=str, separators=(",", ":"))
        for row in rows
    )
    payload = json.dumps(
        {"columns": list(columns), "rows": canonical_rows},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _read_only_sql(sql: str) -> exp.Expression:
    statements = sqlglot.parse(sql, read="duckdb")
    if len(statements) != 1 or statements[0] is None:
        raise ValueError("execute accepts exactly one SQL statement")
    root = statements[0]
    forbidden = (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Alter)
    if isinstance(root, forbidden) or any(root.find(kind) is not None for kind in forbidden):
        raise ValueError("execute accepts read-only SQL")
    return root


def _tables(root: exp.Expression) -> tuple[str, ...]:
    return tuple(sorted({table.name for table in root.find_all(exp.Table) if table.name}))


class DuckDBBackend:
    name = "duckdb"

    def __init__(self, database_path: str | Path = ":memory:", *, threads: int = 1) -> None:
        self.database_path = str(database_path)
        self.connection = duckdb.connect(self.database_path)
        self.connection.execute(f"PRAGMA threads={max(1, int(threads))}")

    @property
    def capabilities(self) -> frozenset[str]:
        return frozenset(
            {
                "schema",
                "query",
                "program",
                "private_realization",
                "layout",
                "index",
                "reusable_computation",
            }
        )

    def close(self) -> None:
        self.connection.close()

    def inspect_schema(self) -> Mapping[str, Any]:
        rows = self.connection.execute(
            """
            SELECT table_schema, table_name, column_name, data_type, ordinal_position
            FROM information_schema.columns
            WHERE table_schema NOT IN ('information_schema', 'pg_catalog')
            ORDER BY table_schema, table_name, ordinal_position
            """
        ).fetchall()
        tables: dict[str, dict[str, Any]] = {}
        for schema, table, column, dtype, _ in rows:
            name = table if schema == "main" else f"{schema}.{table}"
            tables.setdefault(name, {"columns": []})["columns"].append(
                {"name": column, "type": dtype}
            )
        return tables

    def _query(self, operation: str, sql: str) -> OperationObservation:
        started = time.perf_counter()
        try:
            root = _read_only_sql(sql)
            cursor = self.connection.execute(sql)
            rows = cursor.fetchall()
            columns = tuple(item[0] for item in (cursor.description or ()))
            elapsed = (time.perf_counter() - started) * 1000.0
            return OperationObservation(
                operation=operation,
                ok=True,
                elapsed_ms=elapsed,
                value=rows,
                columns=columns,
                objects=_tables(root),
                result_digest=_digest(columns, rows),
                metadata={"sql": sql, "row_count": len(rows)},
            )
        except Exception as exc:
            return OperationObservation(
                operation=operation,
                ok=False,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                error=str(exc),
                metadata={"sql": sql},
            )

    def execute(self, operation: str, arguments: Mapping[str, Any]) -> OperationObservation:
        if operation == "inspect":
            started = time.perf_counter()
            schema = self.inspect_schema()
            tables = tuple(str(value) for value in arguments.get("tables", ()))
            if tables:
                schema = link_schema(schema, tables=tables, top_k=len(tables))
            return OperationObservation(
                operation=operation,
                ok=True,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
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
                operation=operation,
                ok=True,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                value=linked,
                objects=tuple(sorted(linked)),
                metadata={"question": str(arguments.get("question", ""))},
            )
        if operation == "execute":
            sql = arguments.get("sql")
            if sql is None:
                program = arguments.get("program")
                if not isinstance(program, Mapping) or program.get("operation") != "query":
                    raise ValueError("execute requires SQL or a declarative query program")
                sql = program.get("sql")
            return self._query(operation, str(sql))
        if operation == "validate":
            observation = self._query(operation, str(arguments["sql"]))
            if not observation.ok:
                return observation
            checks = arguments.get("checks", {})
            check_results = evaluate_checks(
                observation.columns,
                observation.value,
                checks if isinstance(checks, Mapping) else {},
            )
            return OperationObservation(
                **{
                    **observation.__dict__,
                    "check_results": check_results,
                }
            )
        raise KeyError(f"unsupported DuckDB serving operation: {operation}")

    @staticmethod
    def stage_sql(action: Mapping[str, Any]) -> list[str]:
        operation = str(action["operation"])
        arguments = action.get("arguments", {})
        if operation == "ingest":
            table = quote_identifier(str(arguments["table"]))
            source = str(arguments["source"]).replace("'", "''")
            format_name = str(arguments.get("format", "parquet")).lower()
            if format_name == "parquet":
                reader = f"read_parquet('{source}')"
            elif format_name in {"csv", "tsv"}:
                delimiter = "," if format_name == "csv" else "\\t"
                reader = f"read_csv_auto('{source}', delim='{delimiter}')"
            else:
                raise ValueError(f"unsupported ingest format: {format_name}")
            return [f"CREATE TABLE {table} AS SELECT * FROM {reader}"]
        if operation == "build_index":
            name = quote_identifier(str(arguments["name"]))
            table = quote_identifier(str(arguments["table"]))
            columns = ", ".join(quote_identifier(str(value)) for value in arguments["columns"])
            return [f"CREATE INDEX {name} ON {table} ({columns})"]
        if operation == "drop_index":
            name = quote_identifier(str(arguments["name"]))
            return [f"DROP INDEX IF EXISTS {name}"]
        if operation == "create_artifact":
            name = quote_identifier(str(arguments["name"]))
            sql = str(arguments["sql"])
            _read_only_sql(sql)
            return [f"CREATE TABLE {name} AS {sql}"]
        if operation == "drop_artifact":
            name = quote_identifier(str(arguments["name"]))
            return [f"DROP TABLE IF EXISTS {name}"]
        if operation == "reorganize_layout":
            table_name = str(arguments["table"])
            table = quote_identifier(table_name)
            shadow = quote_identifier(str(arguments.get("shadow_name", f"__logicdb_{table_name}")))
            order = ", ".join(
                quote_identifier(str(value)) for value in arguments.get("order_by", [])
            )
            if not order:
                raise ValueError("reorganize_layout requires order_by columns")
            return [f"CREATE TABLE {shadow} AS SELECT * FROM {table} ORDER BY {order}"]
        raise KeyError(f"unsupported evolution operation: {operation}")

