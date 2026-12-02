from pathlib import Path

import duckdb
import pytest

from logicdb.context import DatabaseContext
from logicdb.evolution.publication import (
    describe_published_actions,
    publish_actions_atomically,
    versions_current,
)
from logicdb.evolution.replay import PairedReplayOutcome
from logicdb.evolution.service import EvolutionService
from logicdb.openops import ActionFamily, OpenOpsAction, PublishedObject


def _relation_action() -> OpenOpsAction:
    return OpenOpsAction(
        action_id="regional_totals",
        family=ActionFamily.REUSABLE,
        operation="create_artifact(name, sql)",
        target="regional_totals",
        arguments={
            "name": "regional_totals",
            "sql": "SELECT region, SUM(amount) total FROM sales GROUP BY region",
            "source_tables": ["sales"],
        },
    )


def test_version_check_requires_both_state_versions() -> None:
    assert versions_current(
        state_version=3,
        schema_version=2,
        base_state_version=3,
        base_schema_version=2,
    )
    assert not versions_current(
        state_version=4,
        schema_version=2,
        base_state_version=3,
        base_schema_version=2,
    )
    assert not versions_current(
        state_version=3,
        schema_version=3,
        base_state_version=3,
        base_schema_version=2,
    )


def test_publication_applies_and_describes_the_same_action(tmp_path: Path) -> None:
    connection = duckdb.connect(str(tmp_path / "publication.duckdb"))
    connection.execute("CREATE TABLE sales(region VARCHAR, amount INTEGER)")
    connection.execute("INSERT INTO sales VALUES ('north', 10), ('south', 20)")
    action = _relation_action()

    elapsed_ms = publish_actions_atomically(connection, [action])
    published = describe_published_actions([action])

    assert elapsed_ms >= 0.0
    assert connection.execute("SELECT SUM(total) FROM regional_totals").fetchone()[0] == 30
    assert published[0].object_id == action.action_id
    assert published[0].definition["operation"] == action.operation_name()
    assert published[0].definition["arguments"] == action.arguments
    connection.close()


def test_publication_rolls_back_the_complete_target_on_failure(tmp_path: Path) -> None:
    connection = duckdb.connect(str(tmp_path / "rollback.duckdb"))
    connection.execute("CREATE TABLE sales(region VARCHAR, amount INTEGER)")
    invalid = OpenOpsAction(
        action_id="invalid",
        family=ActionFamily.INDEX,
        operation="build_index(table, columns)",
        target="missing",
        arguments={"name": "missing_idx", "table": "missing", "columns": ["id"]},
    )

    with pytest.raises(Exception):
        publish_actions_atomically(connection, [_relation_action(), invalid])

    tables = {
        row[0]
        for row in connection.execute("SELECT table_name FROM information_schema.tables").fetchall()
    }
    assert "regional_totals" not in tables
    connection.close()


def test_aggregate_gain_cannot_hide_a_regressing_replay_class() -> None:
    replay = (
        PairedReplayOutcome(
            "fast",
            100.0,
            50.0,
            True,
            3,
            baseline_samples_ms=(99.0, 100.0, 101.0),
            staged_samples_ms=(49.0, 50.0, 51.0),
        ),
        PairedReplayOutcome(
            "slow",
            100.0,
            110.0,
            True,
            3,
            baseline_samples_ms=(99.0, 100.0, 101.0),
            staged_samples_ms=(109.0, 110.0, 111.0),
        ),
    )

    assert sum(item.saving_ms for item in replay) > 0.0
    assert not EvolutionService._positive_continuation(replay, {"fast": 1, "slow": 1})


def test_database_context_routes_exact_published_computation() -> None:
    database = DatabaseContext(backend="duckdb", schema={})
    database.state.publish(
        [
            PublishedObject(
                object_id="artifact-q1",
                family="reusable_computation",
                name="logicdb_artifact_q1",
                definition={
                    "operation": "create_artifact(name, sql)",
                    "arguments": {
                        "name": "logicdb_artifact_q1",
                        "sql": "SELECT region, SUM(v) FROM facts GROUP BY region",
                    },
                },
            )
        ],
        {},
    )

    routed, object_id = database.route_sql(
        "  select region, sum(v) from facts group by region; "
    )
    assert routed == 'SELECT * FROM "logicdb_artifact_q1"'
    assert object_id == "artifact-q1"
    assert database.route_sql("SELECT COUNT(*) FROM facts") == (
        "SELECT COUNT(*) FROM facts",
        None,
    )
