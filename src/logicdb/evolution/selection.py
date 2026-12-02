"""Cost-aware target configuration selection for database evolution.

Candidate generation and physical realization are deliberately outside this
module.  The selector solves one binary configuration problem over typed
OpenOps actions and returns a configuration for private realization.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Hashable, Mapping, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from logicdb.evolution.graph import EvolutionPlan, FactRequirement
from logicdb.evolution.workload import DataAccessFootprint

_RESOURCES = (
    "apply_ms",
    "storage_mb",
    "cpu_ms",
    "io_mb",
    "memory_mb",
    "pressure_ms",
)


@dataclass(frozen=True)
class TargetConfiguration:
    selected_ids: Tuple[str, ...]
    rejected_ids: Mapping[str, str]
    estimated_workload_benefit_ms: float
    estimated_apply_ms: float
    estimated_pressure_ms: float
    estimated_net_ms: float
    resources_used: Mapping[str, float]
    planning_ms: float
    solver_status: str
    objective_by_action: Mapping[str, float] = field(default_factory=dict)
    reachable_base_queries: Mapping[str, Tuple[Hashable, ...]] = field(
        default_factory=dict
    )
    reachable_base_accesses: Mapping[str, Tuple[Hashable, ...]] = field(
        default_factory=dict
    )
    selected_provider_edges: Tuple[Tuple[str, str, str], ...] = ()


@dataclass(frozen=True)
class RouteReachability:
    """Planning-time routes that are guaranteed without physical what-if work.

    ``bypass_queries`` contains actions, such as exact materialized-result
    relations, that deterministically replace the base-table route for listed
    workload queries. ``base_queries`` contains physical actions, such as
    layouts and indexes, and the workload queries that could reach them while
    remaining on the base route.
    """

    query_ids: Tuple[Hashable, ...]
    bypass_queries: Mapping[str, Tuple[Hashable, ...]] = field(
        default_factory=dict
    )
    base_queries: Mapping[str, Tuple[Hashable, ...]] = field(
        default_factory=dict
    )
    access_ids: Tuple[Hashable, ...] = ()
    bypass_accesses: Mapping[str, Tuple[Hashable, ...]] = field(
        default_factory=dict
    )
    base_accesses: Mapping[str, Tuple[Hashable, ...]] = field(
        default_factory=dict
    )
    base_benefits_ms: Mapping[
        str, Mapping[Hashable, float]
    ] = field(default_factory=dict)

    def uses_access_footprints(self) -> bool:
        return bool(self.access_ids or self.bypass_accesses or self.base_accesses)

    def reachability_ids(self) -> Tuple[Hashable, ...]:
        return (
            tuple(dict.fromkeys(self.access_ids))
            if self.uses_access_footprints()
            else tuple(dict.fromkeys(self.query_ids))
        )

    def bypass_map(self) -> Mapping[str, Tuple[Hashable, ...]]:
        return self.bypass_accesses if self.uses_access_footprints() else self.bypass_queries

    def base_map(self) -> Mapping[str, Tuple[Hashable, ...]]:
        return self.base_accesses if self.uses_access_footprints() else self.base_queries


def _topological_action_order(
    plan: EvolutionPlan,
    selected: Set[str],
    provider_edges: Sequence[Tuple[str, str, str]] = (),
) -> Tuple[str, ...]:
    """Order a selected configuration by dependencies and build precedence."""

    children: Dict[str, Set[str]] = {action_id: set() for action_id in selected}
    indegree = {action_id: 0 for action_id in selected}
    edges = [
        (relation.src, relation.dst)
        for relation in tuple(plan.dependencies) + tuple(plan.staging_precedence)
    ]
    edges.extend((provider, consumer) for provider, consumer, _ in provider_edges)
    for source, target in edges:
        if source not in selected or target not in selected or target in children[source]:
            continue
        children[source].add(target)
        indegree[target] += 1
    ready = sorted(action_id for action_id, degree in indegree.items() if degree == 0)
    ordered = []
    while ready:
        action_id = ready.pop(0)
        ordered.append(action_id)
        for child in sorted(children[action_id]):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
                ready.sort()
    if len(ordered) != len(selected):
        raise ValueError("selected configuration contains a dependency cycle")
    return tuple(ordered)


def compile_access_reachability(
    footprints: Sequence[DataAccessFootprint],
    *,
    action_objects: Mapping[str, Sequence[str]],
    bypass_units: Mapping[str, Sequence[str]] | None = None,
    bypass_accesses: Mapping[str, Sequence[Tuple[str, str]]] | None = None,
    action_access_benefits_ms: Mapping[
        str, Mapping[Tuple[str, str], float]
    ] | None = None,
) -> RouteReachability:
    """Compile typed action support from observed SQL/Python access boundaries.

    ``action_objects`` maps a physical action to the base objects it can serve.
    ``bypass_units`` is reserved for validated whole-result replacements.
    Partial replacements use explicit ``(execution_unit, base_object)`` pairs.
    No uncertain lineage is inferred here.
    """

    ordered = tuple(sorted(footprints, key=lambda item: item.unit_id))
    access_ids = tuple(
        sorted(
            {
                (footprint.unit_id, object_name)
                for footprint in ordered
                for object_name in footprint.base_objects
            }
        )
    )
    known_accesses = set(access_ids)
    unit_accesses: Dict[str, Tuple[Tuple[str, str], ...]] = {
        footprint.unit_id: tuple(
            (footprint.unit_id, object_name)
            for object_name in footprint.base_objects
        )
        for footprint in ordered
    }
    compiled_bypasses: Dict[str, Tuple[Hashable, ...]] = {}
    for action_id, unit_ids in dict(bypass_units or {}).items():
        compiled_bypasses[str(action_id)] = tuple(
            sorted(
                {
                    access_id
                    for unit_id in unit_ids
                    for access_id in unit_accesses.get(str(unit_id), ())
                }
            )
        )
    for action_id, pairs in dict(bypass_accesses or {}).items():
        existing = set(compiled_bypasses.get(str(action_id), ()))
        existing.update(
            (str(unit_id), str(object_name).strip().lower())
            for unit_id, object_name in pairs
            if (str(unit_id), str(object_name).strip().lower()) in known_accesses
        )
        compiled_bypasses[str(action_id)] = tuple(sorted(existing))

    base_accesses = {
        str(action_id): tuple(
            access_id
            for access_id in access_ids
            if access_id[1]
            in {
                str(object_name).strip().lower()
                for object_name in object_names
            }
        )
        for action_id, object_names in action_objects.items()
    }
    return RouteReachability(
        query_ids=tuple(footprint.unit_id for footprint in ordered),
        access_ids=access_ids,
        bypass_accesses=compiled_bypasses,
        base_accesses=base_accesses,
        base_benefits_ms={
            str(action_id): {
                (str(unit_id), str(object_name).strip().lower()): max(
                    0.0, float(value)
                )
                for (unit_id, object_name), value in benefits.items()
                if (str(unit_id), str(object_name).strip().lower())
                in known_accesses
            }
            for action_id, benefits in dict(
                action_access_benefits_ms or {}
            ).items()
        },
    )


def _positive_limit(budgets: Mapping[str, Any], aliases: Sequence[str]) -> float:
    for key in aliases:
        try:
            value = float(budgets.get(key, 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0.0:
            return value
    return math.inf


def _action_terms(plan: EvolutionPlan, action_id: str) -> Tuple[float, float, float]:
    action = plan.actions[action_id]
    breakdown = action.benefit_cost_breakdown()
    return (
        float(breakdown["workload_benefit_ms"]),
        max(0.0, float(breakdown["apply_cost_ms"])),
        max(0.0, float(breakdown["pressure_cost_ms"])),
    )


def _fact_requirements(plan: EvolutionPlan) -> Tuple[FactRequirement, ...]:
    """Return the candidate actions that can satisfy each required fact."""

    requirements = {
        (item.action_id, item.fact): item for item in plan.fact_requirements
    }
    for relation in plan.dependencies:
        reason_prefix = "creates_required_fact:"
        fact = (
            relation.reason[len(reason_prefix) :]
            if relation.reason.startswith(reason_prefix)
            else relation.reason
        )
        key = (relation.dst, fact)
        if key not in requirements:
            requirements[key] = FactRequirement(
                action_id=relation.dst,
                fact=fact,
                providers=(relation.src,),
            )
    return tuple(
        sorted(
            requirements.values(),
            key=lambda item: (item.action_id, item.fact, item.providers),
        )
    )


def select_target_configuration(
    plan: EvolutionPlan,
    *,
    budgets: Mapping[str, Any] | None = None,
    routes: RouteReachability | None = None,
) -> TargetConfiguration:
    """Select one minimum-cost target before any physical action is applied.

    The objective is expressed entirely in milliseconds:

        workload benefit - one-time apply cost - interval pressure cost.

    Storage and operational resources are hard constraints.  Dependencies,
    atomic cohorts, hard mutexes, and substitutions are compiled directly into
    the binary program. The solver returns a target set; realization determines
    its valid application order.
    """

    started = time.perf_counter()
    budgets = dict(budgets or {})
    action_ids = tuple(sorted(plan.actions))
    if not action_ids:
        return TargetConfiguration(
            selected_ids=(),
            rejected_ids={},
            estimated_workload_benefit_ms=0.0,
            estimated_apply_ms=0.0,
            estimated_pressure_ms=0.0,
            estimated_net_ms=0.0,
            resources_used={resource: 0.0 for resource in _RESOURCES},
            planning_ms=(time.perf_counter() - started) * 1000.0,
            solver_status="empty_plan",
        )

    position = {action_id: index for index, action_id in enumerate(action_ids)}
    requirements = _fact_requirements(plan)
    provider_edges = tuple(
        (provider, requirement.action_id, requirement.fact)
        for requirement in requirements
        for provider in sorted(set(requirement.providers))
        if provider in position and provider != requirement.action_id
    )
    reachability_ids = routes.reachability_ids() if routes else ()
    edge_offset = len(action_ids)
    edge_position = {
        edge: edge_offset + index for index, edge in enumerate(provider_edges)
    }
    ordered_action_ids = tuple(
        sorted(
            {
                action_id
                for provider, dependent, _ in provider_edges
                for action_id in (provider, dependent)
            }
        )
    )
    order_offset = edge_offset + len(provider_edges)
    order_position = {
        action_id: order_offset + index
        for index, action_id in enumerate(ordered_action_ids)
    }
    reachability_offset = order_offset + len(ordered_action_ids)
    reachability_position = {
        reachability_id: reachability_offset + index
        for index, reachability_id in enumerate(reachability_ids)
    }
    terms = {
        action_id: _action_terms(plan, action_id) for action_id in action_ids
    }
    routed_support: Dict[str, Tuple[Hashable, ...]] = {}
    routed_benefits: Dict[Tuple[str, Hashable], float] = {}
    if routes:
        known_reachability_ids = set(reachability_ids)
        for action_id, covered in routes.base_map().items():
            if action_id not in position:
                continue
            support = tuple(
                dict.fromkeys(
                    reachability_id
                    for reachability_id in covered
                    if reachability_id in known_reachability_ids
                )
            )
            routed_support[action_id] = support
            explicit = {
                reachability_id: float(value)
                for reachability_id, value in dict(
                    routes.base_benefits_ms.get(action_id, {})
                ).items()
                if reachability_id in set(support)
            }
            if explicit:
                routed_benefits.update(
                    ((action_id, reachability_id), value)
                    for reachability_id, value in explicit.items()
                )
            elif support:
                equal_share = terms[action_id][0] / float(len(support))
                routed_benefits.update(
                    ((action_id, reachability_id), equal_share)
                    for reachability_id in support
                )
    interaction_pairs = tuple(sorted(routed_benefits, key=repr))
    interaction_offset = reachability_offset + len(reachability_ids)
    interaction_position = {
        pair: interaction_offset + index
        for index, pair in enumerate(interaction_pairs)
    }
    variable_count = interaction_offset + len(interaction_pairs)
    # scipy.milp minimizes, so gains use negative objective coefficients.
    action_objective = [
        apply_ms
        + pressure_ms
        - (0.0 if action_id in routed_support else benefit_ms)
        for action_id, (benefit_ms, apply_ms, pressure_ms) in (
            (action_id, terms[action_id]) for action_id in action_ids
        )
    ]
    objective = np.asarray(
        [
            *action_objective,
            *([0.0] * len(provider_edges)),
            *([0.0] * len(ordered_action_ids)),
            *([0.0] * len(reachability_ids)),
            *(
                -float(routed_benefits[pair])
                for pair in interaction_pairs
            ),
        ],
        dtype=float,
    )

    rows: list[Dict[int, float]] = []
    lower: list[float] = []
    upper: list[float] = []

    def add_actions(
        coefficients: Mapping[str, float], lb: float, ub: float
    ) -> None:
        row = {
            position[action_id]: float(value)
            for action_id, value in coefficients.items()
            if action_id in position and float(value) != 0.0
        }
        if row:
            rows.append(row)
            lower.append(float(lb))
            upper.append(float(ub))

    for action_id in sorted(plan.gate_failures):
        add_actions({action_id: 1.0}, 0.0, 0.0)

    for requirement in requirements:
        alternatives = tuple(
            edge_position[(provider, requirement.action_id, requirement.fact)]
            for provider in sorted(set(requirement.providers))
            if (provider, requirement.action_id, requirement.fact) in edge_position
        )
        if not alternatives:
            add_actions({requirement.action_id: 1.0}, 0.0, 0.0)
            continue

        # Selecting the dependent chooses exactly one concrete provider edge
        # for this required fact.
        row = {position[requirement.action_id]: -1.0}
        row.update({edge_index: 1.0 for edge_index in alternatives})
        rows.append(row)
        lower.append(0.0)
        upper.append(0.0)

        for provider in sorted(set(requirement.providers)):
            edge = (provider, requirement.action_id, requirement.fact)
            if edge not in edge_position:
                continue
            edge_index = edge_position[edge]
            rows.append(
                {
                    edge_index: 1.0,
                    position[provider]: -1.0,
                }
            )
            lower.append(-math.inf)
            upper.append(0.0)

            # A selected provider edge must point from an earlier action to a
            # later action. This makes every selected dependency chain root in
            # a catalog-satisfied fact and rules out self-supporting cycles.
            big_m = float(len(action_ids) + 1)
            rows.append(
                {
                    order_position[provider]: 1.0,
                    order_position[requirement.action_id]: -1.0,
                    edge_index: big_m,
                }
            )
            lower.append(-math.inf)
            upper.append(big_m - 1.0)

    for relation in plan.atomic_cohorts:
        add_actions({relation.src: 1.0, relation.dst: -1.0}, 0.0, 0.0)

    seen_exclusions = set()
    for relation in tuple(plan.hard_mutex) + tuple(plan.substitutions):
        pair = tuple(sorted((relation.src, relation.dst)))
        if pair in seen_exclusions:
            continue
        seen_exclusions.add(pair)
        add_actions({pair[0]: 1.0, pair[1]: 1.0}, -math.inf, 1.0)

    resource_aliases = {
        "apply_ms": ("apply_ms", "total_apply_ms", "budget_total_ms"),
        "storage_mb": ("storage_mb", "total_storage_mb", "storage_budget_mb"),
        "cpu_ms": ("cpu_ms", "cpu_budget_ms"),
        "io_mb": ("io_mb", "io_budget_mb"),
        "memory_mb": ("memory_mb", "memory_budget_mb"),
        "pressure_ms": ("pressure_ms", "pressure_budget_ms"),
    }
    for resource, aliases in resource_aliases.items():
        limit = _positive_limit(budgets, aliases)
        if not math.isfinite(limit):
            continue
        add_actions(
            {
                action_id: max(
                    0.0,
                    float(plan.budget_use.get(action_id, {}).get(resource, 0.0)),
                )
                for action_id in action_ids
            },
            -math.inf,
            limit,
        )

    if routes:
        known_reachability_ids = set(reachability_ids)
        bypass_by_reachability_id: Dict[Hashable, list[str]] = {
            reachability_id: [] for reachability_id in reachability_ids
        }
        for action_id, covered in routes.bypass_map().items():
            if action_id not in position:
                continue
            for reachability_id in tuple(dict.fromkeys(covered)):
                if reachability_id in known_reachability_ids:
                    bypass_by_reachability_id[reachability_id].append(action_id)

        # b_r is one exactly when workload access r remains on its base route.
        # A query-level route is one coarse access; footprint-aware callers
        # supply one id per execution-unit/object pair.
        for reachability_id in reachability_ids:
            base_variable = reachability_position[reachability_id]
            covering = tuple(
                sorted(set(bypass_by_reachability_id[reachability_id]))
            )
            for action_id in covering:
                rows.append(
                    {
                        base_variable: 1.0,
                        position[action_id]: 1.0,
                    }
                )
                lower.append(-math.inf)
                upper.append(1.0)
            row = {base_variable: 1.0}
            for action_id in covering:
                row[position[action_id]] = 1.0
            rows.append(row)
            lower.append(1.0)
            upper.append(math.inf)

        for action_id, covered in routes.base_map().items():
            if action_id not in position:
                continue
            reachable = tuple(
                dict.fromkeys(
                    reachability_id
                    for reachability_id in covered
                    if reachability_id in known_reachability_ids
                )
            )
            row = {position[action_id]: 1.0}
            for reachability_id in reachable:
                row[reachability_position[reachability_id]] = -1.0
            rows.append(row)
            lower.append(-math.inf)
            upper.append(0.0)

        # z_(a,r) = x_a * b_r. Benefits are earned only for accesses that
        # remain on the base route in the selected joint configuration.
        for (action_id, reachability_id), interaction_index in (
            interaction_position.items()
        ):
            action_index = position[action_id]
            base_index = reachability_position[reachability_id]
            rows.append(
                {interaction_index: 1.0, action_index: -1.0}
            )
            lower.append(-math.inf)
            upper.append(0.0)
            rows.append(
                {interaction_index: 1.0, base_index: -1.0}
            )
            lower.append(-math.inf)
            upper.append(0.0)
            rows.append(
                {
                    interaction_index: 1.0,
                    action_index: -1.0,
                    base_index: -1.0,
                }
            )
            lower.append(-1.0)
            upper.append(math.inf)

    matrix = lil_matrix((len(rows), variable_count), dtype=float)
    for row_index, row in enumerate(rows):
        for column, value in row.items():
            matrix[row_index, column] = value
    constraints = (
        LinearConstraint(
            matrix.tocsr(),
            np.asarray(lower, dtype=float),
            np.asarray(upper, dtype=float),
        )
        if rows
        else None
    )
    lower_bounds = np.zeros(variable_count, dtype=float)
    upper_bounds = np.ones(variable_count, dtype=float)
    for index in order_position.values():
        upper_bounds[index] = float(len(action_ids))
    result = milp(
        c=objective,
        integrality=np.ones(variable_count, dtype=int),
        bounds=Bounds(lower_bounds, upper_bounds),
        constraints=constraints,
        options={"presolve": True},
    )
    if not bool(result.success) or result.x is None:
        raise RuntimeError(
            "target configuration solver failed: %s"
            % (getattr(result, "message", "unknown failure"),)
        )
    primary_status = str(result.message)

    # Resolve utility ties without assigning family-specific priorities.  The
    # primary objective remains unchanged; among equally good configurations,
    # prefer the one that leaves fewer observed accesses on base routes and
    # then fewer selected actions.
    if routes and reachability_ids:
        primary_bound = LinearConstraint(
            objective.reshape(1, -1),
            np.asarray([-math.inf], dtype=float),
            np.asarray(
                [
                    float(result.fun)
                    + max(1e-7, abs(float(result.fun)) * 1e-9)
                ],
                dtype=float,
            ),
        )
        secondary = np.zeros(variable_count, dtype=float)
        for index in reachability_position.values():
            secondary[index] = 1.0
        for index in position.values():
            secondary[index] = 1e-3
        secondary_result = milp(
            c=secondary,
            integrality=np.ones(variable_count, dtype=int),
            bounds=Bounds(lower_bounds, upper_bounds),
            constraints=(
                (constraints, primary_bound)
                if constraints is not None
                else primary_bound
            ),
            options={"presolve": True},
        )
        if bool(secondary_result.success) and secondary_result.x is not None:
            result = secondary_result

    selected_raw = tuple(
        action_id
        for action_id, value in zip(action_ids, result.x[: len(action_ids)])
        if float(value) >= 0.5
    )
    selected_set = set(selected_raw)
    selected_provider_edges = tuple(
        edge
        for edge, index in edge_position.items()
        if float(result.x[index]) >= 0.5
    )
    selected = _topological_action_order(
        plan, selected_set, selected_provider_edges
    )
    remaining_base_accesses = {
        reachability_id
        for reachability_id, index in reachability_position.items()
        if float(result.x[index]) >= 0.5
    }
    rejected: Dict[str, str] = {}
    for action_id in action_ids:
        if action_id in selected_set:
            continue
        if action_id in plan.gate_failures:
            rejected[action_id] = plan.gate_failures[action_id]
            continue
        base_map = routes.base_map() if routes else {}
        reachable = tuple(base_map.get(action_id, ()))
        if (
            routes
            and action_id in base_map
            and not any(
                reachability_id in remaining_base_accesses
                for reachability_id in reachable
            )
        ):
            rejected[action_id] = (
                "no_reachable_workload_access"
                if routes.uses_access_footprints()
                else "no_reachable_query_route"
            )
        else:
            rejected[action_id] = "not_in_minimum_cost_target"

    benefit = sum(
        (
            sum(
                routed_benefits[(action_id, reachability_id)]
                for reachability_id in routed_support[action_id]
                if float(
                    result.x[
                        interaction_position[(action_id, reachability_id)]
                    ]
                )
                >= 0.5
            )
            if action_id in routed_support
            else terms[action_id][0]
        )
        for action_id in selected
    )
    apply_ms = sum(terms[action_id][1] for action_id in selected)
    pressure_ms = sum(terms[action_id][2] for action_id in selected)
    resources = {
        resource: sum(
            max(
                0.0,
                float(plan.budget_use.get(action_id, {}).get(resource, 0.0)),
            )
            for action_id in selected
        )
        for resource in _RESOURCES
    }
    return TargetConfiguration(
        selected_ids=selected,
        rejected_ids=rejected,
        estimated_workload_benefit_ms=benefit,
        estimated_apply_ms=apply_ms,
        estimated_pressure_ms=pressure_ms,
        estimated_net_ms=benefit - apply_ms - pressure_ms,
        resources_used=resources,
        planning_ms=(time.perf_counter() - started) * 1000.0,
        solver_status=(
            primary_status
            if not routes or not reachability_ids
            else "%s; lexicographic tie-break: %s"
            % (primary_status, str(result.message))
        ),
        objective_by_action={
            action_id: (
                sum(
                    routed_benefits[(action_id, reachability_id)]
                    for reachability_id in routed_support[action_id]
                )
                if action_id in routed_support
                else terms[action_id][0]
            )
            - terms[action_id][1]
            - terms[action_id][2]
            for action_id in action_ids
        },
        reachable_base_queries={
            action_id: tuple(
                query_id
                for query_id in routes.base_queries.get(action_id, ())
                if query_id in remaining_base_accesses
            )
            for action_id in sorted(routes.base_queries)
            if action_id in position
        }
        if routes and not routes.uses_access_footprints()
        else {},
        reachable_base_accesses={
            action_id: tuple(
                access_id
                for access_id in routes.base_accesses.get(action_id, ())
                if access_id in remaining_base_accesses
            )
            for action_id in sorted(routes.base_accesses)
            if action_id in position
        }
        if routes and routes.uses_access_footprints()
        else {},
        selected_provider_edges=selected_provider_edges,
    )


def select_sequential_configuration(
    plan: EvolutionPlan,
    *,
    budgets: Mapping[str, Any] | None = None,
) -> TargetConfiguration:
    """Greedily admit positive actions while preserving typed feasibility.

    This selector is the sequential ablation of joint target selection.  It
    orders candidates by standalone net value, then admits one candidate plus
    the prerequisite and atomic closure needed to realize it. Actions admitted
    in earlier steps remain fixed. Physical realization remains
    outside this function and uses the same build-once path as joint targets.
    """

    started = time.perf_counter()
    budgets = dict(budgets or {})
    action_ids = tuple(sorted(plan.actions))
    terms = {
        action_id: _action_terms(plan, action_id) for action_id in action_ids
    }
    requirements = _fact_requirements(plan)
    requirements_by_action: Dict[str, Tuple[FactRequirement, ...]] = {}
    for action_id in action_ids:
        requirements_by_action[action_id] = tuple(
            item for item in requirements if item.action_id == action_id
        )
    atomic_neighbors: Dict[str, Set[str]] = {
        action_id: set() for action_id in action_ids
    }
    for relation in plan.atomic_cohorts:
        atomic_neighbors.setdefault(relation.src, set()).add(relation.dst)
        atomic_neighbors.setdefault(relation.dst, set()).add(relation.src)
    exclusions = {
        tuple(sorted((relation.src, relation.dst)))
        for relation in tuple(plan.hard_mutex) + tuple(plan.substitutions)
    }
    resource_aliases = {
        "apply_ms": ("apply_ms", "total_apply_ms", "budget_total_ms"),
        "storage_mb": ("storage_mb", "total_storage_mb", "storage_budget_mb"),
        "cpu_ms": ("cpu_ms", "cpu_budget_ms"),
        "io_mb": ("io_mb", "io_budget_mb"),
        "memory_mb": ("memory_mb", "memory_budget_mb"),
        "pressure_ms": ("pressure_ms", "pressure_budget_ms"),
    }
    limits = {
        resource: _positive_limit(budgets, aliases)
        for resource, aliases in resource_aliases.items()
    }

    selected: Set[str] = set()
    selected_edges: Set[Tuple[str, str, str]] = set()
    rejected: Dict[str, str] = {}

    def standalone_net(action_id: str) -> float:
        benefit, apply_ms, pressure_ms = terms[action_id]
        return benefit - apply_ms - pressure_ms

    def choose_provider(
        requirement: FactRequirement,
        visiting: Set[str],
    ) -> Tuple[str, Set[str], Set[Tuple[str, str, str]]] | None:
        options = [
            provider
            for provider in requirement.providers
            if provider in plan.actions
            and provider not in plan.gate_failures
            and provider not in visiting
        ]
        for provider in sorted(
            options, key=lambda item: (-standalone_net(item), item)
        ):
            closure = dependency_closure(provider, set(visiting))
            if closure is not None:
                actions, edges = closure
                return provider, actions, edges
        return None

    def dependency_closure(
        action_id: str,
        visiting: Set[str],
    ) -> Tuple[Set[str], Set[Tuple[str, str, str]]] | None:
        if action_id in visiting or action_id in plan.gate_failures:
            return None
        visiting = set(visiting)
        visiting.add(action_id)
        actions = {action_id}
        edges: Set[Tuple[str, str, str]] = set()
        for peer in sorted(atomic_neighbors.get(action_id, ())):
            if peer in visiting:
                continue
            result = dependency_closure(peer, visiting)
            if result is None:
                return None
            peer_actions, peer_edges = result
            actions.update(peer_actions)
            edges.update(peer_edges)
        for requirement in requirements_by_action.get(action_id, ()):
            choice = choose_provider(requirement, visiting)
            if choice is None:
                return None
            provider, provider_actions, provider_edges = choice
            actions.update(provider_actions)
            edges.update(provider_edges)
            edges.add((provider, action_id, requirement.fact))
        return actions, edges

    def feasible(candidate: Set[str]) -> bool:
        if any(pair[0] in candidate and pair[1] in candidate for pair in exclusions):
            return False
        for resource, limit in limits.items():
            if not math.isfinite(limit):
                continue
            used = sum(
                max(
                    0.0,
                    float(
                        plan.budget_use.get(action_id, {}).get(resource, 0.0)
                    ),
                )
                for action_id in candidate
            )
            if used > limit + 1e-9:
                return False
        return True

    ordered = sorted(
        action_ids, key=lambda item: (-standalone_net(item), item)
    )
    for action_id in ordered:
        if action_id in selected:
            continue
        if action_id in plan.gate_failures:
            rejected[action_id] = plan.gate_failures[action_id]
            continue
        closure = dependency_closure(action_id, set())
        if closure is None:
            rejected[action_id] = "unresolved_prerequisite"
            continue
        closure_actions, closure_edges = closure
        additions = closure_actions - selected
        marginal = sum(standalone_net(item) for item in additions)
        if marginal <= 0.0:
            rejected[action_id] = "non_positive_sequential_marginal"
            continue
        proposed = selected | closure_actions
        if not feasible(proposed):
            rejected[action_id] = "sequential_conflict_or_budget"
            continue
        selected = proposed
        selected_edges.update(closure_edges)

    selected_ids = _topological_action_order(plan, selected, tuple(selected_edges))
    for action_id in action_ids:
        if action_id not in selected and action_id not in rejected:
            rejected[action_id] = "not_admitted_sequentially"
    benefit = sum(terms[action_id][0] for action_id in selected_ids)
    apply_ms = sum(terms[action_id][1] for action_id in selected_ids)
    pressure_ms = sum(terms[action_id][2] for action_id in selected_ids)
    resources = {
        resource: sum(
            max(
                0.0,
                float(plan.budget_use.get(action_id, {}).get(resource, 0.0)),
            )
            for action_id in selected_ids
        )
        for resource in _RESOURCES
    }
    return TargetConfiguration(
        selected_ids=selected_ids,
        rejected_ids=rejected,
        estimated_workload_benefit_ms=benefit,
        estimated_apply_ms=apply_ms,
        estimated_pressure_ms=pressure_ms,
        estimated_net_ms=benefit - apply_ms - pressure_ms,
        resources_used=resources,
        planning_ms=(time.perf_counter() - started) * 1000.0,
        solver_status="deterministic_sequential_admission",
        objective_by_action={
            action_id: standalone_net(action_id) for action_id in action_ids
        },
        selected_provider_edges=tuple(sorted(selected_edges)),
    )


__all__ = [
    "RouteReachability",
    "TargetConfiguration",
    "select_sequential_configuration",
    "select_target_configuration",
]
