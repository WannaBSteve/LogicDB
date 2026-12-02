"""Build isolated DuckDB state from benchmark data."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import duckdb


def _quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _duckdb_type(declared_type: str) -> str:
    declared = declared_type.strip().upper()
    if "INT" in declared:
        return "BIGINT"
    if any(token in declared for token in ("REAL", "FLOA", "DOUB", "NUM", "DEC")):
        return "DOUBLE"
    if "BLOB" in declared:
        return "BLOB"
    if "BOOL" in declared:
        return "BOOLEAN"
    return "VARCHAR"


def import_sqlite_database(
    source_path: str | Path,
    destination_path: str | Path,
    *,
    batch_size: int = 2_000,
) -> Path:
    """Copy a SQLite database into a new file-backed DuckDB database."""

    source_path = Path(source_path).resolve()
    destination_path = Path(destination_path).resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if destination_path.exists():
        raise FileExistsError(destination_path)
    destination_path.parent.mkdir(parents=True, exist_ok=True)

    source = sqlite3.connect(f"file:{source_path}?mode=ro", uri=True)
    destination = duckdb.connect(str(destination_path))
    try:
        tables = source.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        for (table_name,) in tables:
            escaped_table = str(table_name).replace('"', '""')
            columns = source.execute(f'PRAGMA table_info("{escaped_table}")').fetchall()
            if not columns:
                continue
            column_names = [str(column[1] or f"column_{column[0]}") for column in columns]
            definitions = ", ".join(
                f"{_quote_identifier(name)} {_duckdb_type(str(column[2] or ''))}"
                for name, column in zip(column_names, columns)
            )
            destination.execute(
                f"CREATE TABLE {_quote_identifier(str(table_name))} ({definitions})"
            )
            cursor = source.execute(f'SELECT * FROM "{escaped_table}"')
            placeholders = ", ".join("?" for _ in column_names)
            insert_sql = (
                f"INSERT INTO {_quote_identifier(str(table_name))} VALUES ({placeholders})"
            )
            while rows := cursor.fetchmany(max(1, batch_size)):
                destination.executemany(insert_sql, rows)
        destination.execute("CHECKPOINT")
    except Exception:
        destination.close()
        source.close()
        destination_path.unlink(missing_ok=True)
        raise
    destination.close()
    source.close()
    return destination_path


def import_csv_table(
    source_path: str | Path,
    destination_path: str | Path,
    *,
    table_name: str = "data",
) -> Path:
    """Copy one CSV table into an isolated DuckDB database."""

    source_path = Path(source_path).resolve()
    destination_path = Path(destination_path).resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if destination_path.exists():
        raise FileExistsError(destination_path)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(destination_path))
    try:
        connection.execute(
            f"CREATE TABLE {_quote_identifier(table_name)} AS "
            "SELECT * FROM read_csv_auto(?, header=true, sample_size=-1)",
            [str(source_path)],
        )
        connection.execute("CHECKPOINT")
    except Exception:
        connection.close()
        destination_path.unlink(missing_ok=True)
        raise
    connection.close()
    return destination_path


__all__ = ["import_csv_table", "import_sqlite_database"]
