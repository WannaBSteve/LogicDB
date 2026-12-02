from logicdb.evolution.graph import (
    ActionSemantics,
    EvolutionPlan,
    FactRequirement,
    TypedRelation,
    build_evolution_plan,
)
from logicdb.evolution.selection import (
    RouteReachability,
    compile_access_reachability,
    select_target_configuration,
)
from logicdb.evolution.workload import build_data_access_footprint
from logicdb.openops.actions import ActionFamily, OpenOpsAction


def _action(identity, benefit, apply, *, family=ActionFamily.INDEX):
    return OpenOpsAction(
        action_id=identity,
        family=family,
        operation="build_index(table, columns)",
        target=identity,
        proposed_exec_gain_ms=float(benefit),
        estimated_apply_ms=float(apply),
    )


def _plan(actions, **relations):
    by_id = {action.action_id: action for action in actions}
    return EvolutionPlan(
        actions=by_id,
        semantics={
            action_id: ActionSemantics(action_id=action_id)
            for action_id in by_id
        },
        budget_use={
            action_id: {
                "apply_ms": action.estimated_apply_ms,
                "storage_mb": action.estimated_storage_mb,
            }
            for action_id, action in by_id.items()
        },
        **relations,
    )


def _typed_action(identity, *, creates, requires=(), benefit=0, apply=1):
    return OpenOpsAction(
        action_id=identity,
        family=ActionFamily.MANIPULATION,
        operation="typed_step_%s()" % identity,
        target=identity,
        metadata={
            "action_semantics": {
                "creates": list(creates),
                "requires": list(requires),
            }
        },
        proposed_exec_gain_ms=float(benefit),
        estimated_apply_ms=float(apply),
    )


def test_target_is_independent_of_input_order():
    first = _action("a", 20, 4)
    second = _action("b", 9, 3)
    selected_forward = select_target_configuration(_plan([first, second]))
    selected_reverse = select_target_configuration(_plan([second, first]))
    assert selected_forward.selected_ids == ("a", "b")
    assert selected_reverse.selected_ids == selected_forward.selected_ids


def test_target_enforces_dependency_and_atomicity():
    provider = _action("reusable_computation", 0, 4, family=ActionFamily.REUSABLE)
    dependent = _action("index", 20, 3)
    plan = _plan(
        [provider, dependent],
        dependencies=(
            TypedRelation("reusable_computation", "index", "dependency", "requires reusable_computation"),
        ),
    )
    target = select_target_configuration(plan)
    assert target.selected_ids == ("reusable_computation", "index")
    assert target.estimated_net_ms == 13


def test_target_selects_lower_cost_alternative_provider():
    expensive = _action("expensive", 0, 12, family=ActionFamily.REUSABLE)
    cheap = _action("cheap", 0, 2, family=ActionFamily.REUSABLE)
    dependent = _action("dependent", 20, 1)
    requirement = FactRequirement(
        action_id="dependent",
        fact="reusable_computation:rollup",
        providers=("expensive", "cheap"),
    )

    forward = select_target_configuration(
        _plan([expensive, dependent, cheap], fact_requirements=(requirement,))
    )
    reverse = select_target_configuration(
        _plan([cheap, dependent, expensive], fact_requirements=(requirement,))
    )

    assert forward.selected_ids == reverse.selected_ids == ("cheap", "dependent")
    assert forward.selected_provider_edges == reverse.selected_provider_edges == (
        ("cheap", "dependent", "reusable_computation:rollup"),
    )


def test_target_rejects_unrooted_two_action_dependency_cycle():
    left = _action("left", 20, 1)
    right = _action("right", 20, 1)
    plan = _plan(
        [left, right],
        fact_requirements=(
            FactRequirement("left", "fact:left-needs", ("right",)),
            FactRequirement("right", "fact:right-needs", ("left",)),
        ),
    )

    target = select_target_configuration(plan)

    assert target.selected_ids == ()
    assert target.selected_provider_edges == ()


def test_target_rejects_unrooted_cycle_with_alternative_internal_edges():
    left = _action("left", 20, 1)
    middle = _action("middle", 20, 1)
    right = _action("right", 20, 1)
    plan = _plan(
        [right, left, middle],
        fact_requirements=(
            FactRequirement("left", "fact:a", ("middle", "right")),
            FactRequirement("middle", "fact:b", ("right",)),
            FactRequirement("right", "fact:c", ("left",)),
        ),
    )

    target = select_target_configuration(plan)

    assert target.selected_ids == ()
    assert target.selected_provider_edges == ()


def test_compiled_plan_selects_one_of_multiple_fact_providers():
    expensive = _typed_action(
        "expensive", creates=("prepared:orders",), apply=12
    )
    cheap = _typed_action("cheap", creates=("prepared:orders",), apply=2)
    dependent = _typed_action(
        "dependent",
        creates=("result:orders",),
        requires=("prepared:orders",),
        benefit=20,
        apply=1,
    )
    plan = build_evolution_plan(
        [dependent, expensive, cheap],
        current_catalog={"facts": []},
    )

    target = select_target_configuration(plan)

    assert target.selected_ids == ("cheap", "dependent")
    assert target.selected_provider_edges == (
        ("cheap", "dependent", "prepared:orders"),
    )


def test_compiled_plan_cannot_select_self_supporting_fact_cycle():
    left = _typed_action(
        "left",
        creates=("fact:left",),
        requires=("fact:right",),
        benefit=20,
    )
    right = _typed_action(
        "right",
        creates=("fact:right",),
        requires=("fact:left",),
        benefit=20,
    )
    plan = build_evolution_plan(
        [right, left],
        current_catalog={"facts": []},
    )

    assert len(plan.fact_requirements) == 2
    target = select_target_configuration(plan)
    assert target.selected_ids == ()
    assert target.selected_provider_edges == ()


def test_target_enforces_conflict_and_apply_budget():
    high = _action("high", 30, 8)
    low = _action("low", 20, 4)
    plan = _plan(
        [high, low],
        hard_mutex=(TypedRelation("high", "low", "hard_mutex", "same slot"),),
    )
    target = select_target_configuration(plan, budgets={"apply_ms": 6})
    assert target.selected_ids == ("low",)


def test_target_excludes_non_positive_and_gated_actions():
    useful = _action("useful", 10, 2)
    harmful = _action("harmful", 2, 5)
    gated = _action("gated", 100, 1)
    plan = _plan(
        [useful, harmful, gated],
        gate_failures={"gated": "unsupported"},
    )
    target = select_target_configuration(plan)
    assert target.selected_ids == ("useful",)
    assert target.rejected_ids["gated"] == "unsupported"
    assert target.rejected_ids["harmful"] == "not_in_minimum_cost_target"


def test_exact_reusable_computation_route_excludes_fully_bypassed_layout():
    reusable_computation = _action("reusable_computation", 20, 2, family=ActionFamily.REUSABLE)
    layout = _action("layout", 10, 1, family=ActionFamily.SCHEMA)
    routes = RouteReachability(
        query_ids=("q0", "q1"),
        bypass_queries={"reusable_computation": ("q0", "q1")},
        base_queries={"layout": ("q0", "q1")},
    )
    target = select_target_configuration(
        _plan([reusable_computation, layout]), routes=routes
    )
    assert target.selected_ids == ("reusable_computation",)
    assert target.rejected_ids["layout"] == "no_reachable_query_route"
    assert target.reachable_base_queries["layout"] == ()


def test_partially_bypassed_layout_remains_reachable():
    reusable_computation = _action("reusable_computation", 20, 2, family=ActionFamily.REUSABLE)
    layout = _action("layout", 10, 1, family=ActionFamily.SCHEMA)
    routes = RouteReachability(
        query_ids=("q0", "q1"),
        bypass_queries={"reusable_computation": ("q0",)},
        base_queries={"layout": ("q0", "q1")},
    )
    target = select_target_configuration(
        _plan([layout, reusable_computation]), routes=routes
    )
    assert set(target.selected_ids) == {"reusable_computation", "layout"}
    assert target.reachable_base_queries["layout"] == ("q1",)


def test_access_footprints_prune_only_the_bypassed_base_object():
    reusable_computation = _action("reusable_computation", 90, 10, family=ActionFamily.REUSABLE)
    orders_layout = _action("orders_layout", 30, 5, family=ActionFamily.SCHEMA)
    products_index = _action("products_index", 20, 5)
    orders_access = ("u0", "orders")
    products_access = ("u0", "products")
    routes = RouteReachability(
        query_ids=(),
        access_ids=(orders_access, products_access),
        bypass_accesses={"reusable_computation": (orders_access,)},
        base_accesses={
            "orders_layout": (orders_access,),
            "products_index": (products_access,),
        },
    )

    target = select_target_configuration(
        _plan([reusable_computation, orders_layout, products_index]), routes=routes
    )

    assert set(target.selected_ids) == {"reusable_computation", "products_index"}
    assert (
        target.rejected_ids["orders_layout"]
        == "no_reachable_workload_access"
    )
    assert target.reachable_base_accesses["orders_layout"] == ()
    assert target.reachable_base_accesses["products_index"] == (
        products_access,
    )


def test_access_footprints_keep_action_for_another_execution_unit():
    reusable_computation = _action("reusable_computation", 90, 10, family=ActionFamily.REUSABLE)
    layout = _action("orders_layout", 30, 5, family=ActionFamily.SCHEMA)
    first = ("u0", "orders")
    second = ("u1", "orders")
    routes = RouteReachability(
        query_ids=(),
        access_ids=(first, second),
        bypass_accesses={"reusable_computation": (first,)},
        base_accesses={"orders_layout": (first, second)},
    )

    target = select_target_configuration(
        _plan([reusable_computation, layout]), routes=routes
    )

    assert set(target.selected_ids) == {"reusable_computation", "orders_layout"}
    assert target.reachable_base_accesses["orders_layout"] == (second,)


def test_partial_bypass_removes_the_bypassed_access_benefit():
    reusable_computation = _action("reusable_computation", 150, 1, family=ActionFamily.REUSABLE)
    index = _action("orders_index", 100, 10)
    dominant = ("u0", "orders")
    residual = ("u1", "orders")
    routes = RouteReachability(
        query_ids=(),
        access_ids=(dominant, residual),
        bypass_accesses={"reusable_computation": (dominant,)},
        base_accesses={"orders_index": (dominant, residual)},
        base_benefits_ms={
            "orders_index": {
                dominant: 99.0,
                residual: 1.0,
            }
        },
    )

    target = select_target_configuration(
        _plan([reusable_computation, index]), routes=routes
    )

    assert target.selected_ids == ("reusable_computation",)
    assert target.rejected_ids["orders_index"] == "not_in_minimum_cost_target"


def test_access_reachability_compiles_sql_and_python_boundaries():
    sql = build_data_access_footprint(
        {
            "execution_unit_id": "u_sql",
            "sql": "SELECT * FROM orders JOIN products USING (product_id)",
        }
    )
    python = build_data_access_footprint(
        {
            "execution_unit_id": "u_python",
            "python_code": "df = read_table('orders')",
            "tool_calls": [
                {"tool": "read_table", "arguments": {"table": "orders"}}
            ],
        }
    )

    routes = compile_access_reachability(
        [sql, python],
        action_objects={
            "index:orders": ["orders"],
            "layout:products": ["products"],
        },
        bypass_units={"reusable_computation:sql-result": [sql.unit_id]},
    )

    assert set(routes.access_ids) == {
        (python.unit_id, "orders"),
        (sql.unit_id, "orders"),
        (sql.unit_id, "products"),
    }
    assert set(routes.bypass_accesses["reusable_computation:sql-result"]) == {
        (sql.unit_id, "orders"),
        (sql.unit_id, "products"),
    }
    assert set(routes.base_accesses["index:orders"]) == {
        (python.unit_id, "orders"),
        (sql.unit_id, "orders"),
    }


def test_route_aware_target_is_independent_of_action_input_order():
    reusable_computation = _action("reusable_computation", 20, 2, family=ActionFamily.REUSABLE)
    layout = _action("layout", 10, 1, family=ActionFamily.SCHEMA)
    routes = RouteReachability(
        query_ids=("q0",),
        bypass_queries={"reusable_computation": ("q0",)},
        base_queries={"layout": ("q0",)},
    )
    forward = select_target_configuration(
        _plan([reusable_computation, layout]), routes=routes
    )
    reverse = select_target_configuration(
        _plan([layout, reusable_computation]), routes=routes
    )
    assert forward.selected_ids == reverse.selected_ids == ("reusable_computation",)


def test_route_aware_target_prefers_bypass_when_primary_utility_ties():
    reusable_computation = _action("reusable_computation", 2, 1, family=ActionFamily.REUSABLE)
    layout = _action("layout", 2, 1, family=ActionFamily.SCHEMA)
    access = ("u0", "orders")
    routes = RouteReachability(
        query_ids=(),
        access_ids=(access,),
        bypass_accesses={"reusable_computation": (access,)},
        base_accesses={"layout": (access,)},
    )

    target = select_target_configuration(
        _plan([layout, reusable_computation]), routes=routes
    )

    assert target.selected_ids == ("reusable_computation",)
    assert target.rejected_ids["layout"] == "no_reachable_workload_access"
