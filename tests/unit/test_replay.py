import sqlite3

import pytest

from logicdb.evolution.replay import (
    CompositeExecutionAdapter,
    ExecutionOutput,
    ExecutionUnitFailed,
    PairedReplayOutcome,
    PythonTraceExecutionAdapter,
    PythonTraceUnit,
    SQLExecutionAdapter,
    SQLExecutionUnit,
    UnknownExecutionUnit,
    UnsupportedExecutionBoundary,
    stable_digest,
)


def _database():
    connection = sqlite3.connect(":memory:")
    connection.execute("create table sales(region text, amount integer)")
    connection.executemany(
        "insert into sales values (?, ?)",
        [("west", 20), ("east", 30), ("west", 10)],
    )
    return connection


def test_sql_adapter_measures_units_and_produces_stable_bag_digest() -> None:
    connection = _database()
    adapter = SQLExecutionAdapter(
        {
            "by_region": SQLExecutionUnit(
                "by_region",
                "select region, sum(amount) as total "
                "from sales group by region order by region",
                order_sensitive=False,
            ),
            "by_region_reverse": SQLExecutionUnit(
                "by_region_reverse",
                "select region, sum(amount) as total "
                "from sales group by region order by region desc",
                order_sensitive=False,
            ),
        },
        connection=connection,
    )

    measured = adapter.measure(["by_region", "by_region_reverse"])

    assert [unit.unit_id for unit in measured.units] == [
        "by_region",
        "by_region_reverse",
    ]
    assert measured.units[0].digest == measured.units[1].digest
    assert measured.units[0].details == {"row_count": 2}
    assert all(unit.elapsed_ms >= 0.0 for unit in measured.units)
    assert measured.total_ms == sum(unit.elapsed_ms for unit in measured.units)


def test_sql_ordered_result_digest_rejects_reversed_ranking() -> None:
    adapter = SQLExecutionAdapter(
        {
            "ascending": (
                "select region, amount from sales order by amount asc"
            ),
            "descending": (
                "select region, amount from sales order by amount desc"
            ),
        },
        connection=_database(),
    )
    measured = adapter.measure(["ascending", "descending"])
    assert measured.digests["ascending"] != measured.digests["descending"]


def test_sql_adapter_passes_opaque_configuration_to_resolver_and_provider() -> None:
    base = _database()
    alternate = _database()
    alternate.execute("update sales set amount = amount * 2")
    configuration = {"connection": alternate, "multiplier": 1}
    seen = []

    def provider(context):
        seen.append(("provider", context))
        return context["connection"]

    def resolver(unit, context):
        seen.append(("resolver", context))
        return SQLExecutionUnit(
            unit.unit_id,
            f"select sum(amount) * {context['multiplier']} as total from sales",
        )

    adapter = SQLExecutionAdapter(
        {"total": "select sum(amount) as total from sales"},
        connection_provider=provider,
        sql_resolver=resolver,
    )
    observed = adapter.measure(["total"], configuration=configuration)
    baseline = SQLExecutionAdapter(
        {"total": "select sum(amount) as total from sales"},
        connection=base,
    ).measure(["total"])

    assert observed.digests["total"] != baseline.digests["total"]
    assert seen == [
        ("provider", configuration),
        ("resolver", configuration),
    ]


def test_sql_validation_replays_and_reports_only_mismatched_units() -> None:
    connection = _database()
    adapter = SQLExecutionAdapter(
        {
            "count": "select count(*) as n from sales",
            "total": "select sum(amount) as total from sales",
        },
        connection=connection,
    )
    reference = adapter.measure(["count", "total"]).digests
    reference["total"] = "not-the-observed-digest"

    validation = adapter.validate(["count", "total"], reference)

    assert not validation.valid
    assert validation.mismatched_unit_ids == ("total",)
    assert validation.units[0].valid
    assert not validation.units[1].valid


def test_python_trace_adapter_dispatches_only_controlled_boundaries() -> None:
    calls = []

    def dispatcher(boundary, arguments, route):
        calls.append((boundary, dict(arguments), route))
        if boundary == "execute":
            return ExecutionOutput(
                value=[{"total": 60}],
                details={"backend_ms": 2.5, "cache_hit": False},
            )
        if boundary == "read_relation":
            return [{"region": "west"}, {"region": "east"}]
        if boundary == "select_relation":
            return {"selected": True, "reusable_computation": "sales_rollup"}
        if boundary == "execute_python":
            return {"answer": sum(arguments["values"])}
        raise AssertionError("the adapter admitted an uncontrolled boundary")

    units = [
        PythonTraceUnit("u_sql", "execute", {"sql": "select sum(amount)"}),
        PythonTraceUnit("u_read", "read_relation", {"table": "sales"}),
        PythonTraceUnit("u_select", "select_relation", {"intent": "regional total"}),
        PythonTraceUnit("u_python", "execute_python", {"values": [20, 30, 10]}),
    ]
    adapter = PythonTraceExecutionAdapter(units, runner=dispatcher)
    route = {"generation": "candidate-7"}

    measured = adapter.measure([unit.unit_id for unit in units], route=route)

    assert [unit.boundary for unit in measured.units] == [
        "execute",
        "read_relation",
        "select_relation",
        "execute_python",
    ]
    assert measured.units[0].details == {
        "backend_ms": 2.5,
        "cache_hit": False,
    }
    assert all(call[2] is route for call in calls)


def test_python_trace_accepts_existing_callable_runners_by_boundary() -> None:
    def execute(arguments, route):
        return {"route": route["name"], "sql": arguments["sql"]}

    def execute_python(arguments):
        # This stands in for the caller's existing sandboxed Python runner.
        return {"result": arguments["precomputed_result"]}

    adapter = PythonTraceExecutionAdapter(
        {
            "sql": {"tool": "execute", "args": {"sql": "select 1"}},
            "python": {
                "boundary": "execute_python",
                "arguments": {"precomputed_result": 7},
            },
        },
        runner={
            "execute": execute,
            "execute_python": execute_python,
        },
    )

    measured = adapter.measure(["sql", "python"], route={"name": "private"})
    validated = adapter.validate(
        ["sql", "python"],
        measured.digests,
        route={"name": "private"},
    )

    assert validated.valid
    assert validated.mismatched_unit_ids == ()


def test_python_trace_rejects_arbitrary_python_or_unknown_tools() -> None:
    with pytest.raises(UnsupportedExecutionBoundary, match="not replayable"):
        PythonTraceUnit("unsafe", "python_eval", {"code": "open('/etc/passwd')"})

    with pytest.raises(UnsupportedExecutionBoundary, match="unsupported boundaries"):
        PythonTraceExecutionAdapter(
            [PythonTraceUnit("safe", "read_relation", {"table": "sales"})],
            runner={
                "read_relation": lambda arguments: [],
                "shell": lambda arguments: None,
            },
        )


def test_adapter_rejects_unknown_units_and_ambiguous_route_context() -> None:
    adapter = SQLExecutionAdapter({"known": "select 1"}, connection=_database())

    with pytest.raises(UnknownExecutionUnit):
        adapter.measure(["missing"])
    with pytest.raises(ValueError, match="route or configuration"):
        adapter.measure(
            ["known"],
            route={"name": "published"},
            configuration={"name": "candidate"},
        )
    with pytest.raises(ValueError, match="missing reference digest"):
        adapter.validate(["known"], {})


def test_runner_failures_are_attributed_to_the_execution_unit() -> None:
    def runner(unit, route):
        raise RuntimeError("backend unavailable")

    adapter = SQLExecutionAdapter(
        {"u1": "select 1"},
        runner=runner,
    )

    with pytest.raises(ExecutionUnitFailed, match="'u1'.*'execute'") as raised:
        adapter.measure(["u1"])

    assert raised.value.unit_id == "u1"
    assert isinstance(raised.value.cause, RuntimeError)


def test_stable_digest_is_type_stable_and_mapping_order_independent() -> None:
    assert stable_digest({"a": 1, "b": [2, 3]}) == stable_digest(
        {"b": [2, 3], "a": 1}
    )
    assert stable_digest([1, 2]) != stable_digest([2, 1])
    assert stable_digest(1) != stable_digest("1")


def test_composite_adapter_replays_and_validates_mixed_execution_units() -> None:
    sql = SQLExecutionAdapter(
        {"sql-unit": "select sum(amount) from sales"},
        connection=_database(),
    )
    python = PythonTraceExecutionAdapter(
        [PythonTraceUnit("python-unit", "execute_python", {"values": [1, 2, 3]})],
        runner=lambda boundary, arguments, route: {
            "sum": sum(arguments["values"]),
            "route": route["name"],
        },
    )
    adapter = CompositeExecutionAdapter(
        {"sql-unit": sql, "python-unit": python}
    )

    measured = adapter.measure(
        ["sql-unit", "python-unit"], route={"name": "candidate"}
    )
    validated = adapter.validate(
        ["sql-unit", "python-unit"],
        measured.digests,
        route={"name": "candidate"},
    )

    assert [unit.boundary for unit in measured.units] == [
        "execute",
        "execute_python",
    ]
    assert validated.valid


def test_timing_envelope_uses_only_baseline_variation() -> None:
    stable = PairedReplayOutcome(
        "q1",
        100.0,
        101.0,
        True,
        3,
        baseline_samples_ms=(99.0, 100.0, 101.0),
        staged_samples_ms=(101.0, 101.0, 101.0),
    )
    regressing = PairedReplayOutcome(
        "q2",
        100.0,
        110.0,
        True,
        3,
        baseline_samples_ms=(99.0, 100.0, 101.0),
        staged_samples_ms=(109.0, 110.0, 111.0),
    )

    assert stable.within_timing_envelope
    assert not regressing.within_timing_envelope
    assert stable.timing_envelope_ms == regressing.timing_envelope_ms
    assert stable.timing_envelope_ms == 2.0
    assert stable.paired_change_ms == 1.0
