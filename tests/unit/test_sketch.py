import json

from logicdb.serving.sketch import (
    AnalyticalSketch,
    AnalyticalWaypoint,
    CheckStatus,
    SketchCheck,
    WaypointStatus,
    fallback_sketch,
    parse_synthesis_response,
    step_prompt,
)


def _sketch() -> AnalyticalSketch:
    return AnalyticalSketch(
        question="Which category lost the most margin?",
        waypoints=[
            AnalyticalWaypoint("W1", "Return-adjusted order-product margin", "one row per order and product"),
            AnalyticalWaypoint("W2", "Category margin delta", "one aligned delta per category", depends_on=["W1"]),
        ],
        checks=[
            SketchCheck("C1", "W1", "campaign events do not duplicate line items"),
            SketchCheck("C2", "W2", "comparison windows use the same category grain"),
        ],
    )


def test_waypoint_requires_multiple_cycles_until_checks_pass() -> None:
    sketch = _sketch()
    first = sketch.apply_observation(action_name="execute", observation={"ok": True, "check_results": {}})
    assert first.next_waypoint_id == "W1"
    assert sketch.waypoint("W1").status == WaypointStatus.ACTIVE

    second = sketch.apply_observation(
        action_name="execute",
        observation={"ok": True, "check_results": {"C1": {"passed": True, "evidence": {"grain": "order-product"}}}},
    )
    assert second.phases == ["inspect", "ground", "execute", "validate"]
    assert sketch.waypoint("W1").status == WaypointStatus.SOLVED
    assert sketch.waypoint("W2").status == WaypointStatus.ACTIVE


def test_failed_check_can_insert_local_repair_and_revisit() -> None:
    sketch = _sketch()
    transition = sketch.apply_observation(
        action_name="execute",
        observation={"ok": True, "check_results": {"C1": False}},
        edit_proposal={
            "kind": "repair_waypoint",
            "waypoint_id": "R1",
            "target": "Deduplicated campaign eligibility",
            "done_when": "one eligibility row per order-product",
        },
    )
    assert transition.edit_applied == "repair_waypoint"
    assert sketch.active_waypoint().waypoint_id == "R1"
    assert sketch.waypoint("W1").status == WaypointStatus.REVISIT
    assert sketch.checks_for("W1")[0].status == CheckStatus.FAILED


def test_revisit_reopens_only_the_target_and_its_dependents() -> None:
    sketch = _sketch()
    sketch.apply_observation(
        action_name="execute",
        observation={"ok": True, "check_results": {"C1": {"passed": True}}},
    )
    sketch.apply_observation(
        action_name="execute",
        observation={"ok": True, "check_results": {"C2": {"passed": True}}},
    )
    assert sketch.complete()

    affected = sketch.revisit_from("W1")

    assert affected == ("W1", "W2")
    assert sketch.waypoint("W1").status == WaypointStatus.ACTIVE
    assert sketch.waypoint("W2").status == WaypointStatus.OPEN
    assert all(check.status == CheckStatus.OPEN for check in sketch.checks)
    assert sketch.waypoint_epoch("W1") == 1
    assert sketch.waypoint_epoch("W2") == 1


def test_agent_cannot_mark_progress_without_observation_checks() -> None:
    sketch = _sketch()
    sketch.apply_observation(
        action_name="execute",
        observation={"ok": True, "status": "checked"},
        edit_proposal={"kind": "mark_checked", "waypoint_id": "W1"},
    )
    assert sketch.waypoint("W1").status == WaypointStatus.ACTIVE


def test_parse_rejects_sql_as_waypoint() -> None:
    payload = {
        "waypoints": [{"id": "W1", "target": "SELECT * FROM orders", "done_when": "rows returned"}],
        "checks": [],
    }
    try:
        parse_synthesis_response("q", json.dumps(payload))
    except ValueError as exc:
        assert "not executable" in str(exc)
    else:
        raise AssertionError("SQL leakage should be rejected")


def test_parse_and_step_prompt_keep_cycle_and_local_context() -> None:
    payload = {
        "waypoints": [
            {"id": "W1", "target": "Relevant western orders", "done_when": "scope is grounded", "depends_on": []},
            {"id": "W2", "target": "Category margin deltas", "done_when": "deltas are aligned", "depends_on": ["W1"]},
        ],
        "checks": [{"id": "C1", "waypoint_id": "W1", "condition": "region filter is grounded"}],
    }
    sketch = parse_synthesis_response("q", json.dumps(payload))
    local = sketch.local_context(data_context=["orders", "customer"], published_relations=["idx:orders.date"])
    prompt = step_prompt(sketch, local)
    assert "Inspect" in prompt and "Ground" in prompt and "Execute" in prompt and "Validate" in prompt
    assert "idx:orders.date" in prompt


def test_fallback_is_small_and_dependency_ordered() -> None:
    sketch = fallback_sketch("q")
    assert len(sketch.waypoints) == 2
    assert sketch.active_waypoint().waypoint_id == "W1"
    assert sketch.waypoint("W2").depends_on == ["W1"]
