"""Deterministic refinement over one realized target configuration."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Sequence, Tuple

from logicdb.evolution.graph import EvolutionPlan
from logicdb.evolution.replay import PairedReplayOutcome


@dataclass(frozen=True)
class DeletionAssessment:
    group_id: str
    removed_action_ids: Tuple[str, ...]
    retained_window_ms: float
    without_window_ms: float
    result_equal: bool
    probe_ms: float
    changed_query_count: int
    reason: str = ""
    repairs_result: bool = False

    @property
    def improvement_ms(self) -> float:
        return float(self.retained_window_ms) - float(self.without_window_ms)


@dataclass(frozen=True)
class RemovalGroup:
    """One canonical dependency-closed deletion from a selected target."""

    group_id: str
    action_ids: Tuple[str, ...]


@dataclass(frozen=True)
class ReplayClass:
    """Repeated executions that are identical within one frozen snapshot."""

    class_id: str
    representative: int
    members: Tuple[int, ...]

    @property
    def frequency(self) -> int:
        return len(self.members)


@dataclass(frozen=True)
class RefinementDecision:
    """One dependency-closed deletion or a harmful non-deletable component."""

    removal: RemovalGroup | None = None
    blocking_action_ids: Tuple[str, ...] = ()


def dependency_removal_closure(
    plan: EvolutionPlan,
    selected_ids: Iterable[str],
    seed_ids: Iterable[str],
    selected_provider_edges: Iterable[Tuple[str, str, str]] = (),
) -> Tuple[str, ...]:
    """Remove seeds and every selected action whose prerequisite disappears."""

    selected = set(selected_ids)
    removed = set(seed_ids) & selected

    atomic_peers = {}
    for relation in plan.atomic_cohorts:
        atomic_peers.setdefault(relation.src, set()).add(relation.dst)
        atomic_peers.setdefault(relation.dst, set()).add(relation.src)
    dependents = {}
    for relation in plan.dependencies:
        dependents.setdefault(relation.src, set()).add(relation.dst)
    for provider, dependent, _ in selected_provider_edges:
        dependents.setdefault(str(provider), set()).add(str(dependent))

    frontier = list(removed)
    while frontier:
        action_id = frontier.pop()
        for peer in atomic_peers.get(action_id, ()):
            if peer in selected and peer not in removed:
                removed.add(peer)
                frontier.append(peer)
        for child in dependents.get(action_id, ()):
            if child in selected and child not in removed:
                removed.add(child)
                frontier.append(child)
    return tuple(sorted(removed))


def canonical_removal_groups(
    groups: Iterable[Tuple[str, Iterable[str]]],
) -> Tuple[RemovalGroup, ...]:
    """Deduplicate deletion closures while preserving deterministic identities."""

    by_actions: Dict[Tuple[str, ...], str] = {}
    for group_id, action_ids in groups:
        closure = tuple(sorted(set(str(value) for value in action_ids)))
        if not closure:
            continue
        identity = str(group_id)
        prior = by_actions.get(closure)
        if prior is None or identity < prior:
            by_actions[closure] = identity
    return tuple(
        RemovalGroup(group_id=by_actions[closure], action_ids=closure)
        for closure in sorted(by_actions)
    )


def has_nontrivial_refinement(
    groups: Sequence[RemovalGroup],
    selected_ids: Iterable[str],
) -> bool:
    """Return whether deletion refinement adds a counterfactual beyond base."""

    selected = frozenset(str(value) for value in selected_ids)
    if len(groups) <= 1:
        return False
    return any(frozenset(group.action_ids) != selected for group in groups)


def interaction_components(
    plan: EvolutionPlan,
    groups: Sequence[RemovalGroup],
    *,
    route_changes: Mapping[str, Iterable[int]] | None = None,
) -> Tuple[Tuple[str, ...], ...]:
    """Partition removal groups whose marginal values can affect one another."""

    if not groups:
        return ()
    changes = {
        str(group_id): frozenset(int(value) for value in values)
        for group_id, values in dict(route_changes or {}).items()
    }
    parent = {group.group_id: group.group_id for group in groups}

    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return
        if left_root < right_root:
            parent[right_root] = left_root
        else:
            parent[left_root] = right_root

    relation_pairs = {
        frozenset((str(relation.src), str(relation.dst)))
        for relation in (
            tuple(plan.dependencies)
            + tuple(plan.atomic_cohorts)
            + tuple(plan.hard_mutex)
            + tuple(plan.substitutions)
        )
    }
    semantics = plan.semantics
    for position, left in enumerate(groups):
        left_actions = set(left.action_ids)
        left_coverage = set().union(
            *(set(semantics[action_id].coverage) for action_id in left.action_ids)
        )
        left_slots = {
            slot
            for action_id in left.action_ids
            for slot, _ in semantics[action_id].exclusive_slots
        }
        for right in groups[position + 1 :]:
            right_actions = set(right.action_ids)
            overlap = bool(left_actions & right_actions)
            related = any(
                pair <= (left_actions | right_actions)
                and bool(pair & left_actions)
                and bool(pair & right_actions)
                for pair in relation_pairs
            )
            right_coverage = set().union(
                *(set(semantics[action_id].coverage) for action_id in right.action_ids)
            )
            shared_coverage = bool(left_coverage & right_coverage)
            right_slots = {
                slot
                for action_id in right.action_ids
                for slot, _ in semantics[action_id].exclusive_slots
            }
            shared_slot = bool(left_slots & right_slots)
            shared_route = bool(
                changes.get(left.group_id, frozenset())
                & changes.get(right.group_id, frozenset())
            )
            if overlap or related or shared_coverage or shared_slot or shared_route:
                union(left.group_id, right.group_id)

    components: Dict[str, list[str]] = {}
    for group in groups:
        components.setdefault(find(group.group_id), []).append(group.group_id)
    return tuple(
        tuple(sorted(values))
        for _, values in sorted(components.items())
    )


def exact_replay_classes(
    *,
    query_indices: Iterable[int],
    queries: Sequence[Mapping[str, Any]],
    left_programs: Sequence[str],
    right_programs: Sequence[str],
    reference_digests: Sequence[str],
    data_epoch: str,
) -> Tuple[ReplayClass, ...]:
    """Compress only executions that are provably identical in one snapshot."""

    classes: Dict[str, list[int]] = {}
    for raw_index in query_indices:
        index = int(raw_index)
        query = queries[index]
        payload = {
            "data_epoch": str(data_epoch),
            "left_program": " ".join(str(left_programs[index]).split()),
            "right_program": " ".join(str(right_programs[index]).split()),
            "parameters": query.get("parameters", query.get("params", ())),
            "reference_digest": str(reference_digests[index]),
        }
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        )
        class_id = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        classes.setdefault(class_id, []).append(index)
    return tuple(
        ReplayClass(
            class_id=class_id,
            representative=min(members),
            members=tuple(sorted(members)),
        )
        for class_id, members in sorted(classes.items())
    )


def choose_best_deletion(
    assessments: Sequence[DeletionAssessment],
) -> DeletionAssessment | None:
    """Return the steepest correct deletion, with a deterministic tie-break."""

    viable = [
        item
        for item in assessments
        if item.result_equal
        and (
            item.repairs_result
            or item.improvement_ms > 0.0
            or (
                item.changed_query_count == 0
                and item.improvement_ms == 0.0
            )
        )
    ]
    if not viable:
        return None
    return min(
        viable,
        key=lambda item: (
            -int(item.repairs_result),
            -item.improvement_ms,
            item.group_id,
        ),
    )


def deletion_stable(
    assessments: Sequence[DeletionAssessment],
) -> bool:
    return choose_best_deletion(assessments) is None


def choose_harmful_removal(
    plan: EvolutionPlan,
    selected_ids: Iterable[str],
    replay: Sequence[PairedReplayOutcome],
    frequencies: Mapping[str, int],
    *,
    deletable_ids: Iterable[str],
    selected_provider_edges: Iterable[Tuple[str, str, str]] = (),
) -> RefinementDecision:
    """Choose the worst harmful member using dependency-closed coverage."""

    selected = tuple(sorted(set(str(value) for value in selected_ids)))
    deletable = set(str(value) for value in deletable_ids)
    by_unit = {outcome.unit_id: outcome for outcome in replay}
    harmful: list[tuple[int, float, str, RemovalGroup]] = []
    blocked: list[tuple[int, float, Tuple[str, ...]]] = []
    groups = canonical_removal_groups(
        (
            action_id,
            dependency_removal_closure(
                plan,
                selected,
                (action_id,),
                selected_provider_edges,
            ),
        )
        for action_id in selected
    )
    for group in groups:
        covered = set().union(
            *(
                set(plan.semantics[action_id].coverage)
                for action_id in group.action_ids
            )
        )
        outcomes = [
            by_unit[unit_id]
            for unit_id in sorted(covered)
            if unit_id in by_unit
        ]
        invalid = bool(outcomes) and any(
            not item.result_equal or not item.within_timing_envelope
            for item in outcomes
        )
        saving = sum(
            item.saving_ms * max(1, int(frequencies.get(item.unit_id, 1)))
            for item in outcomes
        )
        if outcomes and not invalid:
            continue
        rank = 0 if invalid else 1
        if set(group.action_ids) <= deletable:
            harmful.append((rank, saving, group.group_id, group))
        else:
            blocked.append((rank, saving, group.action_ids))
    if harmful:
        return RefinementDecision(removal=min(harmful, key=lambda item: item[:3])[3])
    if blocked:
        return RefinementDecision(
            blocking_action_ids=min(blocked, key=lambda item: item[:2])[2]
        )
    return RefinementDecision()


__all__ = [
    "DeletionAssessment",
    "RemovalGroup",
    "ReplayClass",
    "RefinementDecision",
    "canonical_removal_groups",
    "choose_best_deletion",
    "choose_harmful_removal",
    "deletion_stable",
    "dependency_removal_closure",
    "exact_replay_classes",
    "has_nontrivial_refinement",
    "interaction_components",
]
