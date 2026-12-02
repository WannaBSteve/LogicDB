import json
from pathlib import Path

import duckdb

from logicdb.cli import run_olap


def test_olap_runner_preserves_stream_order_and_runs_model_advisors(
    tmp_path: Path, monkeypatch
) -> None:
    advisor_calls = []

    class RecordingModel:
        def generate(self, task, payload):
            advisor_calls.append((task, payload))
            return {"candidates": []}

    monkeypatch.setattr("logicdb.cli.OpenAIModel", lambda model: RecordingModel())
    database_path = tmp_path / "analytics.duckdb"
    connection = duckdb.connect(str(database_path))
    connection.execute("CREATE TABLE facts AS SELECT i id, i % 4 group_id FROM range(10000) t(i)")
    connection.close()

    workload_path = tmp_path / "workload.jsonl"
    with workload_path.open("w", encoding="utf-8") as output:
        for request_id in range(12):
            output.write(
                json.dumps(
                    {
                        "request_id": request_id,
                        "sql": "SELECT group_id, COUNT(*) FROM facts GROUP BY group_id",
                    }
                )
                + "\n"
            )

    run_path = tmp_path / "run.json"
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "database_path": str(database_path),
                "workload_path": str(workload_path),
                "output_path": str(run_path),
                "evolution_model": "test-model",
                    "engine_threads": 2,
                    "request_workers": 1,
                "workload_window": 8,
                "evolution_every": 4,
                "min_completed": 4,
                "requests": 12,
                "auxiliary_storage_fraction": 0.3,
            }
        ),
        encoding="utf-8",
    )

    assert run_olap(config_path) == 0
    record = json.loads(run_path.read_text(encoding="utf-8"))
    assert record["completed"] == 12
    assert record["engine_threads"] == 2
    assert record["request_workers"] == 1
    assert len(record["queries"]) == 12
    assert all(item["ok"] for item in record["queries"])
    assert {task for task, _ in advisor_calls} == {
        "advise_schema_layout",
        "advise_index",
        "advise_reusable_computation",
    }
    for _, payload in advisor_calls:
        context = payload["database_context"]
        assert "workload_profile" in context
        assert "trace_summary" in context
        assert "execution_trace" not in context
        assert "analytical_evidence" not in context
