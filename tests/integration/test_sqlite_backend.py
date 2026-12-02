import sqlite3
from pathlib import Path

from logicdb.backends import SQLiteBackend


def test_sqlite_backend_reads_without_mutating_database(tmp_path: Path) -> None:
    path = tmp_path / "example.sqlite"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE facts(name TEXT, value INTEGER)")
    connection.execute("INSERT INTO facts VALUES ('a', 1), ('b', 2)")
    connection.commit()
    connection.close()

    backend = SQLiteBackend(path)
    try:
        result = backend.execute("execute", {"sql": "SELECT SUM(value) FROM facts"})
        assert result.ok and result.value == [(3,)]
        rejected = backend.execute("execute", {"sql": "DELETE FROM facts"})
        assert not rejected.ok
    finally:
        backend.close()
