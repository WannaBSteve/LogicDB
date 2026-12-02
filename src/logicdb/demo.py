"""Credential-free end-to-end demonstration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import duckdb

from logicdb.evolution import AdvisorSettings
from logicdb.llm import DeterministicModel
from logicdb.system import LogicDB

QUESTION = "Which region generated the most revenue?"
BASE_SQL = (
    "SELECT region, SUM(amount) AS revenue FROM sales "
    "GROUP BY region ORDER BY revenue DESC"
)


def _responses(sql: str, count: int) -> Dict[str, list[dict[str, Any]]]:
    sketch = {
        "waypoints": [
            {
                "id": "W1",
                "target": "Rank regions by total revenue",
                "done_when": "each region has one revenue value in descending order",
                "depends_on": [],
            }
        ],
        "checks": [
            {
                "id": "C1",
                "waypoint_id": "W1",
                "condition": "the executed result is non-empty",
            }
        ],
    }
    action = {
        "next_action": {
            "op": "validate",
            "args": {"sql": sql, "checks": {"C1": "non_empty"}},
            "conditions_to_validate": ["C1"],
        },
        "sketch_edit": {"kind": "none"},
        "reason": "compute the requested ranking and validate its result",
    }
    return {
        "synthesize_sketch": [sketch for _ in range(count)],
        "resolve_waypoint": [action for _ in range(count)],
        "compose_answer": [
            {"status": "answer", "answer": "See the validated regional revenue ranking."}
            for _ in range(count)
        ],
    }


def _build_database(path: Path) -> None:
    connection = duckdb.connect(str(path))
    connection.execute(
        """
        CREATE TABLE sales AS
        SELECT
            i AS sale_id,
            ['north', 'south', 'east', 'west'][(i % 4) + 1] AS region,
            CAST(((i * 17) % 10000) / 100.0 AS DECIMAL(12, 2)) AS amount
        FROM range(1000000) source(i)
        """
    )
    connection.close()


def run_demo(workdir: Path) -> Dict[str, Any]:
    workdir.mkdir(parents=True, exist_ok=True)
    database_path = workdir / "retail.duckdb"
    if database_path.exists():
        database_path.unlink()
    _build_database(database_path)

    model = DeterministicModel(_responses(BASE_SQL, 6))
    with LogicDB(database_path, model, workload_window=32) as system:
        system.evolution.advisor_settings = AdvisorSettings(
            min_frequency=2,
            max_candidates=4,
            default_apply_ms=0.1,
            default_storage_mb=0.1,
        )
        before = [
            system.serve(QUESTION, request_id=f"before-{index}").to_dict()
            for index in range(5)
        ]
        round_ = system.evolve_async().result()
        if round_.ready:
            system.publish_ready(round_)

        relation_names = [
            item.name
            for item in system.state.published_objects.values()
            if item.family == "reusable_computation"
        ]
        after_sql = (
            f'SELECT * FROM "{relation_names[0]}"'
            if relation_names
            else BASE_SQL
        )
        system.serving.model = DeterministicModel(_responses(after_sql, 1))
        after = system.serve(QUESTION, request_id="after-publication").to_dict()
        return {
            "database": str(database_path),
            "before_requests": len(before),
            "evolution": round_.to_dict(),
            "published_objects": system.database.public_objects(),
            "after_request": after,
        }
