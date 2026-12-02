from logicdb.context import WorkloadContext, WorkloadObservation
from logicdb.evolution.workload import (
    aggregate_data_access_footprints,
    build_data_access_footprint,
    build_data_access_footprints,
)


def test_sql_footprint_uses_resolved_tables_and_columns() -> None:
    footprint = build_data_access_footprint(
        {
            "query_id": "q1",
            "db_id": "sales",
            "sql": (
                "SELECT o.region, sum(r.amount) "
                "FROM orders o JOIN returns r ON o.id=r.order_id "
                "WHERE o.quarter=3 GROUP BY o.region"
            ),
            "ok": True,
            "latency_ms": 17.5,
        }
    )

    assert footprint.execution_mode == "sql"
    assert footprint.base_objects == ("orders", "returns")
    assert all(access.pushdown_capable for access in footprint.accesses)
    by_object = {
        access.object_name: set(access.columns)
        for access in footprint.accesses
    }
    assert by_object["orders"] == {"region", "id", "quarter"}
    assert by_object["returns"] == {"amount", "order_id"}
    assert footprint.unresolved_columns == ()
    assert footprint.observed_cost_ms == 17.5
    assert footprint.sql_fingerprint


def test_sql_footprint_preserves_schema_identity_and_unresolved_columns() -> None:
    footprint = build_data_access_footprint(
        {
            "query_id": "q_schema",
            "sql": (
                "SELECT shared_name FROM main.orders o "
                "JOIN staging.orders s ON o.id=s.id"
            ),
            "ok": True,
        }
    )

    assert footprint.base_objects == ("main.orders", "staging.orders")
    by_object = {
        access.object_name: set(access.columns)
        for access in footprint.accesses
    }
    assert by_object["main.orders"] == {"id"}
    assert by_object["staging.orders"] == {"id"}
    assert footprint.unresolved_columns == ("shared_name",)


def test_python_footprint_uses_observed_openops_reads() -> None:
    footprint = build_data_access_footprint(
        {
            "request_id": "r7",
            "waypoint_id": "w2",
            "db_id": "sales",
            "read_tables": ["orders", "returns"],
            "code": (
                "result = orders.merge(returns, on='order_id')"
                ".query(\"region == 'East Asia'\")"
                ".groupby('quarter').amount.sum()"
            ),
            "tool_calls": [
                {"tool": "read_table", "arguments": {"table": "orders"}},
                {"tool": "read_table", "arguments": {"table": "returns"}},
                {"tool": "execute_python", "arguments": {"code": "result = 1"}},
            ],
            "grouping_columns": ["quarter"],
            "ok": True,
        }
    )

    assert footprint.execution_mode == "python"
    assert footprint.base_objects == ("orders", "returns")
    assert {"join", "filter", "aggregate", "python"}.issubset(
        footprint.operation_shape
    )
    assert not any(access.pushdown_capable for access in footprint.accesses)
    assert footprint.result_grain == "quarter"


def test_reusable_computation_binding_replaces_a_base_read_in_the_observed_footprint() -> None:
    footprint = build_data_access_footprint(
        {
            "request_id": "r8",
            "read_tables": ["q3_adjusted", "products"],
            "mv_tables_used": ["q3_adjusted"],
            "code": "result = q3_adjusted.merge(products).groupby('market').sum()",
            "ok": True,
        },
        known_relations={"q3_adjusted"},
    )

    assert footprint.reusable_computation_objects == ("q3_adjusted",)
    assert footprint.base_objects == ("products",)
    assert footprint.access_ids() == ((footprint.unit_id, "products"),)


def test_invalid_footprints_are_excluded_from_the_frozen_window() -> None:
    footprints = build_data_access_footprints(
        [
            {"query_id": "q1", "sql": "select * from t", "ok": True},
            {"query_id": "q2", "sql": "select * from t", "ok": False},
        ]
    )
    assert len(footprints) == 1
    assert footprints[0].request_key == "q1"


def test_repeated_footprints_are_aggregated_with_frequency_and_cost() -> None:
    first = build_data_access_footprint(
        {
            "query_id": "q1",
            "sql": "select sum(v) from t",
            "ok": True,
            "latency_ms": 10,
        }
    )
    second = build_data_access_footprint(
        {
            "query_id": "q2",
            "sql": "select sum(v) from t",
            "ok": True,
            "latency_ms": 30,
        }
    )
    aggregated = aggregate_data_access_footprints((first, second))

    assert len(aggregated) == 1
    assert aggregated[0].frequency == 2
    assert aggregated[0].observed_cost_ms == 20


def test_workload_context_separates_complete_trace_from_retained_evidence() -> None:
    context = WorkloadContext(0)
    context.extend(
        (
            WorkloadObservation(
                "r1", "execute", {"sql": "bad"}, (), 4.0, False, waypoint_id="W1"
            ),
            WorkloadObservation(
                "r1", "execute", {"sql": "select 1"}, (), 2.0, True, waypoint_id="W1"
            ),
            WorkloadObservation(
                "r1", "execute", {"sql": "select 2"}, (), 1.0, True, waypoint_id="W2"
            ),
        )
    )
    context.finalize_evidence("r1", ("W2",))

    assert len(context.trace_records()) == 3
    assert [row["waypoint_id"] for row in context.evidence_records()] == ["W2"]
    assert [row["analytical_evidence"] for row in context.evolution_records()] == [
        False,
        False,
        True,
    ]


def test_failed_attempt_in_solved_waypoint_is_not_analytical_evidence() -> None:
    context = WorkloadContext(0)
    context.extend(
        (
            WorkloadObservation(
                "r1", "execute", {"sql": "bad"}, (), 4.0, False, waypoint_id="W1"
            ),
            WorkloadObservation(
                "r1", "execute", {"sql": "select 1"}, (), 2.0, True, waypoint_id="W1"
            ),
        )
    )
    context.finalize_evidence("r1", ("W1",))

    assert [row["analytical_evidence"] for row in context.evolution_records()] == [
        False,
        True,
    ]


def test_analytical_evidence_keeps_only_the_final_waypoint_epoch() -> None:
    context = WorkloadContext(0)
    context.extend(
        (
            WorkloadObservation(
                "r1",
                "execute",
                {"sql": "select old"},
                (),
                2.0,
                True,
                waypoint_id="W1",
                metadata={"waypoint_epoch": 0},
            ),
            WorkloadObservation(
                "r1",
                "execute",
                {"sql": "select repaired"},
                (),
                2.0,
                True,
                waypoint_id="W1",
                metadata={"waypoint_epoch": 1},
            ),
        )
    )
    context.finalize_evidence("r1", {"W1": 1})

    assert [row["analytical_evidence"] for row in context.evolution_records()] == [
        False,
        True,
    ]
