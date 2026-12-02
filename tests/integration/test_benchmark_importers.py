import csv
import sqlite3
from pathlib import Path

import duckdb

from logicdb.evaluation import import_csv_table, import_sqlite_database


def test_sqlite_import_creates_an_isolated_duckdb_copy(tmp_path: Path) -> None:
    source = tmp_path / "source.sqlite"
    sqlite = sqlite3.connect(source)
    sqlite.execute("CREATE TABLE facts(name TEXT, value INTEGER)")
    sqlite.execute("INSERT INTO facts VALUES ('a', 1), ('b', 2)")
    sqlite.commit()
    sqlite.close()

    destination = import_sqlite_database(source, tmp_path / "state.duckdb")
    copied = duckdb.connect(str(destination))
    try:
        assert copied.execute("SELECT SUM(value) FROM facts").fetchone() == (3,)
        copied.execute("INSERT INTO facts VALUES ('c', 4)")
    finally:
        copied.close()

    original = sqlite3.connect(source)
    try:
        assert original.execute("SELECT COUNT(*) FROM facts").fetchone() == (2,)
    finally:
        original.close()


def test_csv_import_creates_a_file_backed_table(tmp_path: Path) -> None:
    source = tmp_path / "table.csv"
    with source.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["region", "revenue"])
        writer.writerow(["east", 7])
        writer.writerow(["west", 11])

    destination = import_csv_table(source, tmp_path / "table.duckdb")
    copied = duckdb.connect(str(destination), read_only=True)
    try:
        assert copied.execute("SELECT SUM(revenue) FROM data").fetchone() == (18,)
    finally:
        copied.close()
