from pathlib import Path

import duckdb

from logicdb.backends import DuckDBBackend


def test_duckdb_backend_executes_only_read_operations(tmp_path: Path) -> None:
    path = tmp_path / "test.duckdb"
    connection = duckdb.connect(str(path))
    connection.execute("CREATE TABLE items(id INTEGER, value INTEGER)")
    connection.execute("CREATE TABLE customers(customer_id INTEGER, region VARCHAR)")
    connection.execute("INSERT INTO items VALUES (1, 10), (2, 20)")
    connection.close()

    backend = DuckDBBackend(path)
    try:
        observation = backend.execute(
            "validate",
            {"sql": "SELECT SUM(value) AS total FROM items", "checks": {"C1": "one_row"}},
        )
        assert observation.ok
        assert observation.value == [(30,)]
        assert observation.check_results["C1"]["passed"]

        linked = backend.execute(
            "schema_link", {"question": "total item value", "top_k": 1}
        )
        assert linked.ok
        assert tuple(linked.value) == ("items",)

        rejected = backend.execute("execute", {"sql": "DROP TABLE items"})
        assert not rejected.ok
        assert "read-only" in rejected.error
    finally:
        backend.close()

