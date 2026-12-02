from logicdb.evolution.graph import (
    TrajectoryAugmentedWorkloadProfile,
    build_evolution_plan,
    build_trajectory_augmented_workload_profile,
    project_advisor_views,
    select_feasible_transition,
)
from logicdb.evolution.workload import DataAccessFootprint, ObjectAccess
from logicdb.openops.actions import ActionFamily, OpenOpsAction


def _action(
    action_id,
    family,
    operation,
    target,
    *,
    arguments=None,
    metadata=None,
    gain=100.0,
    apply=10.0,
    store=0.0,
    epoch=7,
    depends_on=None,
    conflicts_with=None,
):
    return OpenOpsAction(
        action_id=action_id,
        family=family,
        operation=operation,
        target=target,
        arguments=dict(arguments or {}),
        metadata=dict(metadata or {}),
        proposed_exec_gain_ms=gain,
        estimated_apply_ms=apply,
        estimated_storage_mb=store,
        schema_epoch=epoch,
        depends_on=list(depends_on or []),
        conflicts_with=list(conflicts_with or []),
    )


def _catalog():
    return {
        "schema_epoch": 7,
        "tables": ["orders", "lineitem"],
        "indexes": [],
        "reusable_computations": [],
        "layouts": {"orders": "heap"},
    }


def test_profile_is_canonical_and_llm_label_is_non_authoritative():
    common = {
        "request_id": "q1",
        "database": "sales",
        "tables": ["orders", "lineitem"],
        "sql": (
            "SELECT o.region, SUM(l.amount) FROM orders o "
            "JOIN lineitem l ON o.id=l.order_id GROUP BY o.region"
        ),
        "result_grain": "region",
    }
    first = build_trajectory_augmented_workload_profile(
        query_records=[dict(common, intent_label="Revenue by region")],
        sketch_records=[
            {
                "request_id": "q1",
                "waypoints": ["link orders", "aggregate revenue"],
                "checks": ["one row per region"],
            }
        ],
        trajectory_records=[
            {
                "request_id": "q1",
                "repair_label": "fix join key",
                "latency_ms": 42,
                "validation_status": "passed",
                "result_digest": "digest-q1",
            }
        ],
        relation_use_records=[
            {
                "request_id": "q1",
                "relation": "regional_rollup",
                "relation_used": True,
                "relation_payoff_ms": 12,
            }
        ],
    )
    second = build_trajectory_augmented_workload_profile(
        query_records=[dict(common, intent_label="Regional sales totals")]
    )

    first_unit = first.ordered_units()[0]
    second_unit = second.ordered_units()[0]
    assert first_unit.unit_id == second_unit.unit_id
    assert first_unit.intent_labels == ("Revenue by region",)
    assert first_unit.repairs == ("fix join key",)
    assert first_unit.relation_uses == 1
    assert first_unit.relation_payoff_ms == 12.0
    footprint = first.ordered_footprints()[0]
    assert footprint.base_objects == ("lineitem", "orders")
    assert footprint.observed_cost_ms == 42.0
    assert footprint.validated is True

    views = project_advisor_views(first, _catalog(), {"pressure": {"cpu": 0.2}})
    assert set(views) == {"schema_layout", "index", "reusable_computation"}
    assert views["schema_layout"].units[0]["repairs"] == ("fix join key",)
    assert views["reusable_computation"].units[0]["relation_payoff_ms"] == 12.0
    assert views["index"].units[0]["execution_modes"] == ("sql",)
    assert views["index"].units[0]["data_access_objects"] == (
        "lineitem",
        "orders",
    )
    assert all(
        set(access) == {
            "object",
            "source",
            "kind",
            "columns",
            "pushdown_capable",
        }
        for access in views["index"].units[0]["data_accesses"]
    )


def test_profile_joins_access_and_measurement_evidence_and_round_trips(tmp_path):
    profile = build_trajectory_augmented_workload_profile(
        query_records=[
            {
                "request_id": "q1",
                "database": "sales",
                "sql": "SELECT SUM(amount) FROM orders WHERE region = 'EU'",
                "predicate_columns": ["region"],
                "result_grain": "scalar",
            }
        ],
        trajectory_records=[
            {
                "request_id": "q1",
                "latency_ms": 37.5,
                "result_digest": "digest-q1",
                "validation_status": "passed",
                "trace_id": "trace-q1",
            }
        ],
    )

    footprint = profile.ordered_footprints()[0]
    assert footprint.base_objects == ("orders",)
    assert footprint.observed_cost_ms == 37.5
    assert footprint.result_digest == "digest-q1"
    assert footprint.provenance == ("trace-q1",)

    restored = TrajectoryAugmentedWorkloadProfile.from_json(profile.to_json())
    assert restored == profile
    assert isinstance(restored.ordered_footprints()[0], DataAccessFootprint)
    assert isinstance(restored.ordered_footprints()[0].accesses[0], ObjectAccess)
    assert restored.to_json() == profile.to_json()

    profile_path = tmp_path / "state" / "workload-profile.json"
    profile.save_json(profile_path)
    assert TrajectoryAugmentedWorkloadProfile.load_json(profile_path) == profile
    assert not profile_path.with_name(profile_path.name + ".tmp").exists()


def test_failed_execution_does_not_enter_validated_access_footprints():
    profile = build_trajectory_augmented_workload_profile(
        query_records=[
            {
                "request_id": "q_failed",
                "database": "sales",
                "sql": "SELECT SUM(amount) FROM orders",
            }
        ],
        trajectory_records=[
            {
                "request_id": "q_failed",
                "validation_status": "mismatch",
                "result_digest": "wrong",
            }
        ],
    )
    assert profile.ordered_footprints() == []


def test_unexecuted_query_remains_demand_but_not_validated_access_evidence():
    profile = build_trajectory_augmented_workload_profile(
        query_records=[
            {
                "request_id": "q_unexecuted",
                "database": "sales",
                "sql": "SELECT COUNT(*) FROM orders",
            }
        ]
    )
    assert len(profile.ordered_units()) == 1
    assert profile.ordered_footprints() == []


def test_profile_distinguishes_reusable_computation_access_in_advisor_projection():
    profile = build_trajectory_augmented_workload_profile(
        query_records=[
            {
                "request_id": "q_reusable_computation",
                "database": "sales",
                "sql": "SELECT region, revenue FROM regional_rollup",
                "result_grain": "region",
                "validated": True,
                "result_digest": "digest-reusable_computation",
            }
        ],
        known_relations=["regional_rollup"],
    )
    footprint = profile.ordered_footprints()[0]
    assert footprint.base_objects == ()
    assert footprint.reusable_computation_objects == ("regional_rollup",)
    row = project_advisor_views(profile, _catalog(), {})["reusable_computation"].units[0]
    assert row["base_access_objects"] == ()
    assert row["reusable_computation_access_objects"] == ("regional_rollup",)


def test_reusable_computation_to_index_dependency_is_derived():
    reusable_computation = _action(
        "P_rollup",
        ActionFamily.REUSABLE,
        "create_artifact(name, spec, budget)",
        "regional_rollup",
        arguments={"name": "regional_rollup", "source_tables": ["orders"]},
    )
    index = _action(
        "I_rollup_region",
        ActionFamily.INDEX,
        "build_index(table, keys, include, type)",
        "regional_rollup",
        arguments={"table": "regional_rollup", "keys": ["region"]},
    )

    plan = build_evolution_plan([index, reusable_computation], current_catalog=_catalog())

    assert {(edge.src, edge.dst) for edge in plan.dependencies} == {
        ("P_rollup", "I_rollup_region")
    }
    dag = plan.to_action_dag()
    assert [(edge.src, edge.dst) for edge in dag.dependency_edges()] == [
        ("P_rollup", "I_rollup_region")
    ]


def test_required_fact_keeps_all_alternative_providers():
    providers = [
        _action(
            action_id,
            ActionFamily.MANIPULATION,
            "prepare_relation(name)",
            action_id,
            metadata={"action_semantics": {"creates": ["prepared:orders"]}},
        )
        for action_id in ("P_slow", "P_fast")
    ]
    consumer = _action(
        "I_consumer",
        ActionFamily.MANIPULATION,
        "consume_relation(name)",
        "orders",
        metadata={"action_semantics": {"requires": ["prepared:orders"]}},
    )

    plan = build_evolution_plan(
        [consumer, *providers],
        current_catalog={"schema_epoch": 7, "facts": []},
    )

    assert plan.dependencies == ()
    assert len(plan.fact_requirements) == 1
    requirement = plan.fact_requirements[0]
    assert requirement.action_id == "I_consumer"
    assert requirement.fact == "prepared:orders"
    assert requirement.providers == ("P_fast", "P_slow")
    assert plan.to_action_dag().dependency_edges() == []


def test_different_primary_layouts_are_hard_mutex():
    clustered = _action(
        "S_clustered",
        ActionFamily.SCHEMA,
        "reorganize_layout(table, spec)",
        "orders",
        arguments={"table": "orders", "layout": "clustered_date"},
    )
    partitioned = _action(
        "S_partitioned",
        ActionFamily.SCHEMA,
        "reorganize_layout(table, spec)",
        "orders",
        arguments={"table": "orders", "layout": "partitioned_region"},
    )

    plan = build_evolution_plan([clustered, partitioned], current_catalog=_catalog())

    assert {(edge.src, edge.dst) for edge in plan.hard_mutex} == {
        ("S_clustered", "S_partitioned")
    }
    assert plan.to_action_dag().conflict_pairs() == {
        ("S_clustered", "S_partitioned")
    }


def test_two_indexes_on_same_table_coexist():
    by_date = _action(
        "I_date",
        ActionFamily.INDEX,
        "build_index(table, keys, include, type)",
        "orders",
        arguments={"table": "orders", "keys": ["order_date"]},
    )
    by_customer = _action(
        "I_customer",
        ActionFamily.INDEX,
        "build_index(table, keys, include, type)",
        "orders",
        arguments={"table": "orders", "keys": ["customer_id"]},
    )

    plan = build_evolution_plan([by_date, by_customer], current_catalog=_catalog())

    assert plan.hard_mutex == ()
    selected = select_feasible_transition(plan, budgets={"apply_ms": 100})
    assert set(selected.selected_ids) == {"I_date", "I_customer"}


def test_layout_orders_index_build_without_forcing_selection_dependency():
    layout = _action(
        "S_orders_date",
        ActionFamily.SCHEMA,
        "reorganize_layout(table, spec)",
        "orders",
        arguments={"table": "orders", "layout": "clustered_date"},
    )
    index = _action(
        "I_orders_date",
        ActionFamily.INDEX,
        "build_index(table, keys, include, type)",
        "orders",
        arguments={"table": "orders", "keys": ["order_date"]},
    )

    plan = build_evolution_plan(
        [index, layout],
        current_catalog=_catalog(),
        realization_capabilities={"index_on_layout": True},
    )

    assert plan.dependencies == ()
    assert {(edge.src, edge.dst) for edge in plan.staging_precedence} == {
        ("S_orders_date", "I_orders_date")
    }
    selected = select_feasible_transition(plan, budgets={"apply_ms": 100})
    assert set(selected.selected_ids) == {"S_orders_date", "I_orders_date"}


def test_non_indexable_layout_conflicts_with_index_on_same_table():
    layout = _action(
        "S_orders_date",
        ActionFamily.SCHEMA,
        "reorganize_layout(table, spec)",
        "orders",
        arguments={"table": "orders", "layout": "clustered_date"},
    )
    index = _action(
        "I_orders_date",
        ActionFamily.INDEX,
        "build_index(table, keys, include, type)",
        "orders",
        arguments={"table": "orders", "keys": ["order_date"]},
    )

    plan = build_evolution_plan(
        [index, layout],
        current_catalog=_catalog(),
        realization_capabilities={"index_on_layout": False},
    )
    transition = select_feasible_transition(plan, budgets={"apply_ms": 1000.0})

    assert plan.staging_precedence == ()
    assert len(plan.hard_mutex) == 1
    assert plan.hard_mutex[0].reason.startswith("backend_cannot_bind_index_to_layout")
    assert len({"S_orders_date", "I_orders_date"} & set(transition.selected_ids)) == 1


def test_index_and_reusable_computation_coexist_without_automatic_mutex():
    index = _action(
        "I_orders_date",
        ActionFamily.INDEX,
        "build_index(table, keys, include, type)",
        "orders",
        arguments={"table": "orders", "keys": ["order_date"]},
    )
    reusable_computation = _action(
        "P_regional",
        ActionFamily.REUSABLE,
        "create_artifact(name, spec, budget)",
        "regional_rollup",
        arguments={"name": "regional_rollup", "source_tables": ["orders"]},
    )

    plan = build_evolution_plan([index, reusable_computation], current_catalog=_catalog())

    assert plan.hard_mutex == ()
    selected = select_feasible_transition(plan, budgets={"apply_ms": 100})
    assert set(selected.selected_ids) == {"I_orders_date", "P_regional"}


def test_drop_and_action_requiring_object_are_hard_mutex():
    catalog = dict(_catalog(), reusable_computations=["regional_rollup"])
    drop = _action(
        "P_drop",
        ActionFamily.REUSABLE,
        "drop_reusable_computation(name)",
        "regional_rollup",
        arguments={"name": "regional_rollup"},
    )
    refresh = _action(
        "P_refresh",
        ActionFamily.REUSABLE,
        "refresh_reusable_computation(name, policy)",
        "regional_rollup",
        arguments={"name": "regional_rollup"},
    )

    plan = build_evolution_plan([drop, refresh], current_catalog=catalog)

    assert {(edge.src, edge.dst) for edge in plan.hard_mutex} == {
        ("P_drop", "P_refresh")
    }
    assert "invalidates_required_fact:reusable_computation:regional_rollup" in plan.hard_mutex[0].reason


def test_budget_competition_is_not_a_conflict_edge():
    first = _action(
        "I_first",
        ActionFamily.INDEX,
        "build_index(table, keys, include, type)",
        "orders",
        arguments={"table": "orders", "keys": ["order_date"]},
        gain=100,
        apply=10,
        store=70,
    )
    second = _action(
        "I_second",
        ActionFamily.INDEX,
        "build_index(table, keys, include, type)",
        "lineitem",
        arguments={"table": "lineitem", "keys": ["order_id"]},
        gain=90,
        apply=10,
        store=70,
    )

    plan = build_evolution_plan([first, second], current_catalog=_catalog())
    selected = select_feasible_transition(plan, budgets={"storage_mb": 100})

    assert plan.hard_mutex == ()
    assert plan.to_action_dag().conflict_pairs() == set()
    assert selected.selected_ids == ["I_first"]
    assert selected.rejected_ids["I_second"] == "exceed_budget:storage_mb"


def test_family_apply_budget_is_enforced_without_conflict_edge():
    first = _action(
        "I_first",
        ActionFamily.INDEX,
        "build_index(table, keys, include, type)",
        "orders",
        arguments={"table": "orders", "keys": ["order_date"]},
        gain=100,
        apply=40,
    )
    second = _action(
        "I_second",
        ActionFamily.INDEX,
        "build_index(table, keys, include, type)",
        "lineitem",
        arguments={"table": "lineitem", "keys": ["order_id"]},
        gain=90,
        apply=35,
    )

    plan = build_evolution_plan([first, second], current_catalog=_catalog())
    selected = select_feasible_transition(
        plan,
        budgets={"apply_ms": 200, "family_apply_ms": {"index": 60}},
    )

    assert plan.hard_mutex == ()
    assert selected.selected_ids == ["I_first"]
    assert selected.rejected_ids["I_second"] == "exceed_family_budget:index"


def test_stale_schema_epoch_is_a_hard_gate():
    stale = _action(
        "I_stale",
        ActionFamily.INDEX,
        "build_index(table, keys, include, type)",
        "orders",
        arguments={"table": "orders", "keys": ["order_date"]},
        epoch=6,
    )

    plan = build_evolution_plan([stale], current_catalog=_catalog())
    dag, gates = plan.executable_inputs()
    selected = select_feasible_transition(plan)

    assert gates == {"I_stale": "schema_epoch_mismatch"}
    assert dag.nodes == {}
    assert selected.selected_ids == []
    assert selected.rejected_ids == {"I_stale": "schema_epoch_mismatch"}


def test_minimum_window_benefit_is_a_hard_gate():
    weak = _action(
        "I_weak",
        ActionFamily.INDEX,
        "build_index(table, keys, include, type)",
        "orders",
        arguments={"table": "orders", "keys": ["order_date"]},
        gain=4,
        apply=1,
    )

    plan = build_evolution_plan(
        [weak],
        current_catalog=_catalog(),
        runtime_state={"min_proposed_gain_ms": 10},
    )

    assert plan.gate_failures == {"I_weak": "window_benefit_below_minimum"}


def test_relations_do_not_require_advisor_declarations():
    reusable_computation = _action(
        "P_base",
        ActionFamily.REUSABLE,
        "create_artifact(name, spec, budget)",
        "hot_orders",
        arguments={"name": "hot_orders", "source_tables": ["orders"]},
        depends_on=[],
        conflicts_with=[],
    )
    index = _action(
        "I_child",
        ActionFamily.INDEX,
        "build_index(table, keys, include, type)",
        "hot_orders",
        arguments={"table": "hot_orders", "keys": ["customer_id"]},
        depends_on=[],
        conflicts_with=[],
    )
    layout_a = _action(
        "S_a",
        ActionFamily.SCHEMA,
        "reorganize_layout(table, spec)",
        "orders",
        arguments={"table": "orders", "layout": "clustered"},
        conflicts_with=[],
    )
    layout_b = _action(
        "S_b",
        ActionFamily.SCHEMA,
        "reorganize_layout(table, spec)",
        "orders",
        arguments={"table": "orders", "layout": "partitioned"},
        conflicts_with=[],
    )

    plan = build_evolution_plan(
        [reusable_computation, index, layout_a, layout_b],
        current_catalog=_catalog(),
    )

    assert ("P_base", "I_child") in {
        (edge.src, edge.dst) for edge in plan.dependencies
    }
    assert ("S_a", "S_b") in {
        (edge.src, edge.dst) for edge in plan.hard_mutex
    }


def test_backend_single_incarnation_does_not_merge_independent_layout_candidates():
    orders = _action(
        "L_orders",
        ActionFamily.SCHEMA,
        "reorganize_layout(table, spec)",
        "orders",
        arguments={"table": "orders", "layout": "cluster:date"},
    )
    lineitem = _action(
        "L_lineitem",
        ActionFamily.SCHEMA,
        "reorganize_layout(table, spec)",
        "lineitem",
        arguments={"table": "lineitem", "layout": "cluster:order"},
    )

    plan = build_evolution_plan(
        [orders, lineitem],
        current_catalog=_catalog(),
        realization_capabilities={"layout_single_incarnation": True},
    )

    assert plan.atomic_cohorts == ()


def test_publication_unit_merges_only_actions_in_the_same_physical_delta():
    orders = _action(
        "L_orders",
        ActionFamily.SCHEMA,
        "reorganize_layout(table, spec)",
        "orders",
        arguments={"table": "orders", "layout": "cluster:date"},
        metadata={"action_semantics": {"publication_unit": "layout-generation-7"}},
    )
    lineitem = _action(
        "L_lineitem",
        ActionFamily.SCHEMA,
        "reorganize_layout(table, spec)",
        "lineitem",
        arguments={"table": "lineitem", "layout": "cluster:order"},
        metadata={"action_semantics": {"publication_unit": "layout-generation-7"}},
    )
    independent = _action(
        "L_customer",
        ActionFamily.SCHEMA,
        "reorganize_layout(table, spec)",
        "customer",
        arguments={"table": "customer", "layout": "cluster:key"},
    )

    plan = build_evolution_plan(
        [orders, lineitem, independent],
        current_catalog=_catalog(),
        realization_capabilities={"layout_single_incarnation": True},
    )

    assert {(edge.src, edge.dst) for edge in plan.atomic_cohorts} == {
        ("L_lineitem", "L_orders")
    }


def test_physical_identity_derives_duplicate_or_conflict_without_advisor_edges():
    same_left = _action(
        "A_same_left",
        ActionFamily.REUSABLE,
        "create_artifact(name, spec, budget)",
        "hot_orders",
        arguments={"name": "hot_orders", "spec": {"sql": "SELECT count(*) FROM orders"}},
    )
    same_right = _action(
        "A_same_right",
        ActionFamily.REUSABLE,
        "create_artifact(name, spec, budget)",
        "hot_orders",
        arguments={"name": "hot_orders", "spec": {"sql": "SELECT count(*) FROM orders"}},
    )
    different = _action(
        "A_different",
        ActionFamily.REUSABLE,
        "create_artifact(name, spec, budget)",
        "hot_orders",
        arguments={"name": "hot_orders", "spec": {"sql": "SELECT sum(total) FROM orders"}},
    )

    plan = build_evolution_plan(
        [same_left, same_right, different], current_catalog=_catalog()
    )

    substitution_pairs = {
        frozenset((edge.src, edge.dst)) for edge in plan.substitutions
    }
    mutex_pairs = {frozenset((edge.src, edge.dst)) for edge in plan.hard_mutex}
    assert frozenset(("A_same_left", "A_same_right")) in substitution_pairs
    assert frozenset(("A_same_left", "A_different")) in mutex_pairs
    assert frozenset(("A_same_right", "A_different")) in mutex_pairs


def test_dependency_closure_is_ranked_as_a_unit():
    support = _action(
        "P_reusable_computation",
        ActionFamily.REUSABLE,
        "create_artifact(name, spec, budget)",
        "rollup",
        arguments={"name": "rollup", "source_tables": ["orders"]},
        metadata={"support_only": True},
        gain=5,
        apply=20,
    )
    child = _action(
        "I_reusable_computation",
        ActionFamily.INDEX,
        "build_index(table, keys, include, type)",
        "rollup",
        arguments={"table": "rollup", "keys": ["region"]},
        gain=80,
        apply=10,
    )

    plan = build_evolution_plan([child, support], current_catalog=_catalog())
    selected = select_feasible_transition(plan, budgets={"apply_ms": 40})

    assert selected.selected_ids == ["P_reusable_computation", "I_reusable_computation"]
    assert selected.selected_closures[0]["root_id"] == "I_reusable_computation"
    assert selected.selected_closures[0]["closed_net_ms"] == 55.0


def test_explicit_joint_publication_unit_is_selected_as_one_delta():
    reusable_computation = _action(
        "P_joint",
        ActionFamily.REUSABLE,
        "create_artifact(name, spec, budget)",
        "rollup",
        arguments={"name": "rollup", "source_tables": ["orders"]},
        metadata={"action_semantics": {"atomic_with": ["I_joint"]}},
        gain=100,
        apply=10,
    )
    index = _action(
        "I_joint",
        ActionFamily.INDEX,
        "build_index(table, keys, include, type)",
        "rollup",
        arguments={"table": "rollup", "keys": ["region"]},
        gain=0,
        apply=20,
    )

    plan = build_evolution_plan([reusable_computation, index], current_catalog=_catalog())
    selected = select_feasible_transition(plan, budgets={"apply_ms": 100})

    assert set(selected.selected_ids) == {"P_joint", "I_joint"}
    assert set(selected.selected_closures[0]["added_ids"]) == {
        "P_joint",
        "I_joint",
    }


def test_explicit_joint_publication_unit_is_rejected_when_joint_net_is_negative():
    left = _action(
        "P_left",
        ActionFamily.REUSABLE,
        "create_artifact(name, spec, budget)",
        "left",
        arguments={"name": "left", "source_tables": ["orders"]},
        metadata={"action_semantics": {"atomic_with": ["P_right"]}},
        gain=20,
        apply=10,
    )
    right = _action(
        "P_right",
        ActionFamily.REUSABLE,
        "create_artifact(name, spec, budget)",
        "right",
        arguments={"name": "right", "source_tables": ["orders"]},
        gain=0,
        apply=20,
    )

    plan = build_evolution_plan([left, right], current_catalog=_catalog())
    selected = select_feasible_transition(plan, budgets={"apply_ms": 100})

    assert selected.selected_ids == []
    assert selected.rejected_ids == {
        "P_left": "non_positive_closed_utility",
        "P_right": "non_positive_closed_utility",
    }
