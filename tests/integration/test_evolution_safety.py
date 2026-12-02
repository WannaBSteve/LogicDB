from pathlib import Path

import duckdb

from logicdb.demo import BASE_SQL, QUESTION, _responses
from logicdb.evolution import AdvisorSettings
from logicdb.llm import DeterministicModel
from logicdb.system import LogicDB


def _database(path: Path) -> None:
    connection = duckdb.connect(str(path))
    connection.execute(
        "CREATE TABLE sales AS SELECT i id, "
        "CASE WHEN i % 2 = 0 THEN 'east' ELSE 'west' END region, "
        "CAST(i % 100 AS DECIMAL(12,2)) amount FROM range(100000) source(i)"
    )
    connection.close()


def test_async_evolution_uses_private_state_and_rejects_stale_publication(
    tmp_path: Path,
) -> None:
    path = tmp_path / "analytics.duckdb"
    _database(path)
    model = DeterministicModel(_responses(BASE_SQL, 6))
    with LogicDB(path, model, workload_window=16) as system:
        system.evolution.advisor_settings = AdvisorSettings(
            min_frequency=2,
            max_candidates=4,
            default_apply_ms=0.1,
            default_storage_mb=0.1,
        )
        for index in range(4):
            assert system.serve(QUESTION, request_id=f"request-{index}").status == "answered"

        pending = system.evolve_async()
        # Foreground serving remains available while private realization runs.
        assert system.serve(QUESTION, request_id="overlap").status == "answered"
        round_ = pending.result()
        assert round_.ready

        # A newer publication invalidates a target compiled from the prior state.
        system.state.publish([], {"source": "concurrent-publication"})
        system.publish_ready(round_)
        assert not round_.ready
        assert round_.reason == "stale_database_state"
        assert not round_.published
        assert round_.private_database is None
        assert round_.private_directory is None
