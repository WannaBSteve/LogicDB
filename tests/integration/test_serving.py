from pathlib import Path

import duckdb

from logicdb.backends import DuckDBBackend
from logicdb.context import DatabaseContext, WorkloadContext
from logicdb.llm import DeterministicModel
from logicdb.serving import BaseServingService, ServingService


def test_sketch_guided_serving_records_validated_work(tmp_path: Path) -> None:
    path = tmp_path / "serving.duckdb"
    connection = duckdb.connect(str(path))
    connection.execute("CREATE TABLE sales(region VARCHAR, amount INTEGER)")
    connection.execute("INSERT INTO sales VALUES ('north', 10), ('south', 20)")
    connection.close()
    backend = DuckDBBackend(path)
    workload = WorkloadContext(20)
    native_workload = WorkloadContext(20)
    database = DatabaseContext(
        backend="duckdb",
        schema=backend.inspect_schema(),
        capabilities=backend.capabilities,
    )
    model = DeterministicModel(
        {
            "synthesize_sketch": [
                {
                    "waypoints": [
                        {
                            "id": "W1",
                            "target": "rank regions by revenue",
                            "done_when": "one revenue value is returned for each region",
                            "depends_on": [],
                        }
                    ],
                    "checks": [
                        {"id": "C1", "waypoint_id": "W1", "condition": "result is non-empty"}
                    ],
                }
            ],
            "resolve_waypoint": [
                {
                    "next_action": {
                        "op": "validate",
                        "args": {
                            "sql": "SELECT region, SUM(amount) revenue FROM sales GROUP BY region",
                            "checks": {"C1": "non_empty"},
                        },
                    },
                    "sketch_edit": {"kind": "none"},
                }
            ],
            "compose_answer": [{"status": "answer", "answer": "South has the most revenue."}],
        }
    )
    try:
        result = ServingService(
            backend,
            model,
            database,
            workload,
            native_workload_context=native_workload,
        ).serve(
            "Which region has the most revenue?", request_id="request-1"
        )
        assert result.status == "answered"
        assert result.sketch["complete"]
        assert len(workload.records()) == 1
        assert workload.records()[0]["validated"]
        assert workload.records()[0]["waypoint_id"] == "W1"
        assert "check_results" in workload.records()[0]
        assert len(native_workload.records()) == 1
        assert native_workload.records()[0]["waypoint_id"] == ""
        assert "check_results" not in native_workload.records()[0]
    finally:
        backend.close()


def test_base_serving_executes_without_sketch_state(tmp_path: Path) -> None:
    path = tmp_path / "base-serving.duckdb"
    connection = duckdb.connect(str(path))
    connection.execute("CREATE TABLE sales(region VARCHAR, amount INTEGER)")
    connection.execute("INSERT INTO sales VALUES ('north', 10), ('south', 20)")
    connection.close()
    backend = DuckDBBackend(path)
    workload = WorkloadContext(20)
    database = DatabaseContext(
        backend="duckdb",
        schema=backend.inspect_schema(),
        capabilities=backend.capabilities,
    )
    model = DeterministicModel(
        {
            "resolve_request": [
                {
                    "next_action": {
                        "op": "execute",
                        "args": {
                            "sql": "SELECT region FROM sales ORDER BY amount DESC LIMIT 1"
                        },
                    }
                },
                {"answer": "South has the most revenue."},
            ]
        }
    )
    try:
        result = BaseServingService(backend, model, database, workload).serve(
            "Which region has the most revenue?", request_id="request-1"
        )
        assert result.status == "answered"
        assert result.answer == "South has the most revenue."
        assert result.sketch == {}
        assert result.trace[0].waypoint_id == ""
        assert workload.records()[0]["operation"] == "execute"
        assert workload.records()[0]["validated"]
    finally:
        backend.close()
