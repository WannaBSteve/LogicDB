from dataclasses import dataclass

import duckdb

from logicdb.evolution.route_cost import (
    BackendCostProfile,
    DuckDBRouteLatencyEstimator,
    RouteEstimate,
    estimate_workload_benefit,
)


@dataclass
class IndexCandidate:
    table: str = "facts"
    cols: tuple[str, ...] = ("k",)


@dataclass
class ReusableCandidate:
    name: str = "cached_result"
    estimated_size_mb: float = 0.001
    row_count: int = 10


def _fixture():
    connection = duckdb.connect(":memory:")
    connection.execute(
        "CREATE TABLE facts AS SELECT i::BIGINT id, (i % 10)::BIGINT k, "
        "repeat('x', 20) payload FROM range(10000) r(i)"
    )
    query = {"sql": "SELECT k, count(*) FROM facts WHERE k=1 GROUP BY k"}
    estimator = DuckDBRouteLatencyEstimator(
        connection,
        profile=BackendCostProfile(maximum_index_scan_fraction=0.20),
    )
    estimator.prepare((query,), {0: 20.0}, start_idx=1, window_queries=8)
    return connection, query, estimator


def test_duckdb_plan_and_completed_execution_calibrate_route_cost() -> None:
    connection, query, estimator = _fixture()
    try:
        work = estimator.explain_work(query["sql"])
        assert work is not None
        assert work.scans[0].table == "facts"
        assert estimator.report()["calibration_samples"] == 1

        estimate = estimator.estimate_index(query, 20.0, IndexCandidate())
        assert isinstance(estimate, RouteEstimate)
        assert 0.0 < estimate.saving_ms <= 20.0
        assert estimate.candidate_ms == estimate.current_ms - estimate.saving_ms
    finally:
        connection.close()


def test_workload_estimate_preserves_signed_candidate_deltas() -> None:
    connection, query, estimator = _fixture()
    try:
        estimate = estimate_workload_benefit(
            estimator,
            "reusable_computation",
            (query, query),
            {0: 20.0, 1: 20.0},
            ReusableCandidate(),
        )
        assert estimate.requested_units == 2
        assert estimate.estimated_units == 2
        assert estimate.saving_ms == estimate.current_ms - estimate.candidate_ms
    finally:
        connection.close()


def test_program_estimate_changes_only_declared_database_work() -> None:
    connection, _, estimator = _fixture()
    program = {
        "execution_mode": "hybrid",
        "database_accesses": [
            {
                "action": "query_sql",
                "arguments": {"sql": "SELECT * FROM facts WHERE k=1"},
                "execution_ms": 12.0,
            }
        ],
    }
    try:
        estimate = estimator.estimate_index(program, 30.0, IndexCandidate())
        assert isinstance(estimate, RouteEstimate)
        assert estimate.current_ms == 30.0
        assert estimate.details["measured_unaffected_ms"] >= 18.0
    finally:
        connection.close()
