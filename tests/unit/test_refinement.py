from logicdb.evolution.graph import ActionSemantics, EvolutionPlan, TypedRelation
from logicdb.evolution.refinement import (
    DeletionAssessment,
    canonical_removal_groups,
    choose_best_deletion,
    choose_harmful_removal,
    dependency_removal_closure,
    exact_replay_classes,
    has_nontrivial_refinement,
    interaction_components,
)
from logicdb.evolution.replay import PairedReplayOutcome
from logicdb.openops.actions import ActionFamily, OpenOpsAction


def _plan():
    actions = {
        identity: OpenOpsAction(
            action_id=identity,
            family=ActionFamily.REUSABLE,
            operation="create_artifact(name, spec, budget)",
            target=identity,
        )
        for identity in ("parent", "child", "peer", "independent")
    }
    return EvolutionPlan(
        actions=actions,
        semantics={
            identity: ActionSemantics(action_id=identity) for identity in actions
        },
        dependencies=(
            TypedRelation("parent", "child", "dependency", "child requires parent"),
        ),
        atomic_cohorts=(
            TypedRelation("parent", "peer", "atomic_cohort", "same unit"),
        ),
    )


def test_removal_closure_follows_atomicity_and_dependencies():
    closure = dependency_removal_closure(
        _plan(),
        ("parent", "child", "peer", "independent"),
        ("parent",),
    )
    assert closure == ("child", "parent", "peer")


def test_removal_closure_follows_the_provider_edge_chosen_by_target():
    closure = dependency_removal_closure(
        _plan(),
        ("parent", "child", "peer", "independent"),
        ("independent",),
        (("independent", "child", "fact:prepared"),),
    )
    assert closure == ("child", "independent")


def test_choose_steepest_correct_deletion_is_deterministic():
    assessments = [
        DeletionAssessment("b", ("b",), 100, 80, True, 1, 1),
        DeletionAssessment("a", ("a",), 100, 80, True, 1, 1),
        DeletionAssessment("wrong", ("wrong",), 100, 10, False, 1, 1),
        DeletionAssessment("slower", ("slower",), 100, 110, True, 1, 1),
    ]
    assert choose_best_deletion(assessments).group_id == "a"


def test_no_positive_correct_deletion_is_stable():
    assessments = [
        DeletionAssessment("a", ("a",), 100, 100, True, 1, 1),
        DeletionAssessment("b", ("b",), 100, 90, False, 1, 1),
    ]
    assert choose_best_deletion(assessments) is None


def test_unused_group_is_removed_without_probe():
    assessment = DeletionAssessment("unused", ("unused",), 100, 100, True, 0, 0)
    assert choose_best_deletion([assessment]) == assessment


def test_correctness_repair_precedes_a_faster_but_still_valid_deletion():
    repair = DeletionAssessment(
        "repair",
        ("bad",),
        100,
        110,
        True,
        1,
        1,
        repairs_result=True,
    )
    faster = DeletionAssessment("faster", ("slow",), 100, 70, True, 1, 1)
    assert choose_best_deletion([faster, repair]) == repair


def test_single_complete_removal_group_needs_no_refinement():
    groups = canonical_removal_groups(
        [
            ("remove:a", ("a",)),
            ("duplicate", ("a",)),
        ]
    )
    assert len(groups) == 1
    assert not has_nontrivial_refinement(groups, ("a",))


def test_multiple_partial_removal_groups_enable_refinement():
    groups = canonical_removal_groups(
        [
            ("remove:a", ("a",)),
            ("remove:b", ("b",)),
        ]
    )
    assert has_nontrivial_refinement(groups, ("a", "b"))


def test_interaction_components_join_shared_coverage_and_dependencies():
    plan = _plan()
    plan.semantics["parent"] = ActionSemantics(
        action_id="parent", coverage=frozenset({"workload:a"})
    )
    plan.semantics["independent"] = ActionSemantics(
        action_id="independent", coverage=frozenset({"workload:b"})
    )
    groups = canonical_removal_groups(
        [
            ("parent", ("parent",)),
            ("child", ("child",)),
            ("independent", ("independent",)),
        ]
    )
    assert interaction_components(plan, groups) == (
        ("child", "parent"),
        ("independent",),
    )


def test_interaction_components_join_shared_changed_routes():
    groups = canonical_removal_groups(
        [
            ("parent", ("parent",)),
            ("independent", ("independent",)),
        ]
    )
    assert interaction_components(
        _plan(),
        groups,
        route_changes={"parent": (3, 4), "independent": (4, 8)},
    ) == (("independent", "parent"),)


def test_exact_replay_classes_preserve_frequency_and_split_bindings():
    queries = [
        {"sql": "select * from t where id = ?", "parameters": [1]},
        {"sql": " select *  from t where id = ? ", "parameters": [1]},
        {"sql": "select * from t where id = ?", "parameters": [2]},
    ]
    classes = exact_replay_classes(
        query_indices=range(3),
        queries=queries,
        left_programs=[query["sql"] for query in queries],
        right_programs=[query["sql"] for query in queries],
        reference_digests=("same", "same", "other"),
        data_epoch="epoch-7",
    )
    assert sorted(item.frequency for item in classes) == [1, 2]
    assert sorted(item.members for item in classes) == [(0, 1), (2,)]


def test_harmful_removal_preserves_dependency_closure():
    plan = _plan()
    plan.semantics["parent"] = ActionSemantics(
        action_id="parent", coverage=frozenset({"bad"})
    )
    plan.semantics["child"] = ActionSemantics(
        action_id="child", coverage=frozenset({"good-child"})
    )
    plan.semantics["peer"] = ActionSemantics(
        action_id="peer", coverage=frozenset({"good-peer"})
    )
    plan.semantics["independent"] = ActionSemantics(
        action_id="independent", coverage=frozenset({"good-independent"})
    )
    replay = (
        PairedReplayOutcome("bad", 10.0, 30.0, True, 3),
        PairedReplayOutcome("good-child", 10.0, 9.0, True, 3),
        PairedReplayOutcome("good-peer", 10.0, 9.0, True, 3),
        PairedReplayOutcome("good-independent", 10.0, 5.0, True, 3),
    )

    decision = choose_harmful_removal(
        plan,
        plan.actions,
        replay,
        {item.unit_id: 1 for item in replay},
        deletable_ids=plan.actions,
    )

    assert decision.removal is not None
    assert decision.removal.action_ids == ("child", "parent", "peer")


def test_harmful_non_deletable_component_blocks_publication():
    plan = _plan()
    for action_id in plan.actions:
        plan.semantics[action_id] = ActionSemantics(
            action_id=action_id,
            coverage=frozenset({action_id}),
        )
    replay = tuple(
        PairedReplayOutcome(
            action_id,
            10.0,
            20.0 if action_id == "parent" else 5.0,
            True,
            3,
        )
        for action_id in plan.actions
    )

    decision = choose_harmful_removal(
        plan,
        plan.actions,
        replay,
        {item.unit_id: 1 for item in replay},
        deletable_ids=("child", "peer", "independent"),
    )

    assert decision.removal is None
    assert decision.blocking_action_ids == ("child", "parent", "peer")
