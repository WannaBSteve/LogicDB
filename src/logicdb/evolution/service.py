"""End-to-end workload-driven database evolution."""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import duckdb

from logicdb.backends.duckdb import DuckDBBackend, quote_identifier
from logicdb.context import DatabaseContext, WorkloadContext
from logicdb.openops import (
    OpenOpsAction,
    OpenOpsRegistry,
    OperationMode,
    default_registry,
)

from .candidates import (
    AdvisorSettings,
    CandidateAdvisor,
    IndexAdvisor,
    LayoutAdvisor,
    ReusableComputationAdvisor,
    launch_advisors,
)
from .construction import ConstructionCostModel
from .graph import EvolutionPlan, build_evolution_plan
from .publication import (
    describe_published_actions,
    publish_actions_atomically,
    versions_current,
)
from .realization import (
    DuckDBPrivateTarget,
    action_is_deletable,
    discard_private_target,
)
from .refinement import choose_harmful_removal
from .replay import PairedReplayOutcome, compare_sql_routes
from .route_cost import DuckDBRouteLatencyEstimator, estimate_workload_benefit
from .selection import (
    RouteReachability,
    TargetConfiguration,
    compile_access_reachability,
    select_target_configuration,
)
from .workload import (
    DataAccessFootprint,
    aggregate_data_access_footprints,
    build_data_access_footprints,
)

ReplayOutcome = PairedReplayOutcome


@dataclass
class EvolutionRound:
    plan: EvolutionPlan
    target: TargetConfiguration
    selected_actions: tuple[OpenOpsAction, ...]
    refined_actions: tuple[OpenOpsAction, ...]
    replay: tuple[ReplayOutcome, ...]
    apply_ms: float
    planning_ms: float
    private_database: Optional[Path]
    private_directory: Optional[Path]
    ready: bool
    reason: str
    stage_times_ms: Dict[str, float] = field(default_factory=dict)
    stage_counts: Dict[str, int] = field(default_factory=dict)
    safeguard_funnel: Dict[str, Any] = field(default_factory=dict)
    base_state_version: int = 0
    base_schema_version: int = 0
    realization_strategy: str = ""
    removed_action_ids: tuple[str, ...] = ()
    published: bool = False
    publication_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        replay = []
        for item in self.replay:
            replay.append(
                {
                    **item.__dict__,
                    "paired_changes_ms": item.paired_changes_ms,
                    "paired_change_ms": item.paired_change_ms,
                    "saving_ms": item.saving_ms,
                    "regression_ms": item.regression_ms,
                    "timing_envelope_ms": item.timing_envelope_ms,
                    "within_timing_envelope": item.within_timing_envelope,
                }
            )
        return {
            "target": list(self.target.selected_ids),
            "refined": [action.action_id for action in self.refined_actions],
            "removed": list(self.removed_action_ids),
            "replay": replay,
            "apply_ms": self.apply_ms,
            "planning_ms": self.planning_ms,
            "realization_strategy": self.realization_strategy,
            "ready": self.ready,
            "reason": self.reason,
            "base_state_version": self.base_state_version,
            "base_schema_version": self.base_schema_version,
            "published": self.published,
            "publication_ms": self.publication_ms,
            "stage_times_ms": dict(self.stage_times_ms),
            "stage_counts": dict(self.stage_counts),
            "safeguard_funnel": dict(self.safeguard_funnel),
        }


def _record_sql(record: Mapping[str, Any]) -> str:
    direct = str(record.get("sql") or "").strip()
    if direct:
        return direct
    arguments = record.get("arguments")
    if isinstance(arguments, Mapping):
        return str(arguments.get("sql") or "").strip()
    return ""


class EvolutionService:
    """Compile one target, realize it once, refine by deletion, and publish."""

    def __init__(
        self,
        backend: DuckDBBackend,
        database_context: DatabaseContext,
        workload_context: WorkloadContext,
        *,
        budgets: Optional[Mapping[str, float]] = None,
        advisor_settings: AdvisorSettings = AdvisorSettings(),
        replay_repetitions: int = 3,
        construction_cost_model: ConstructionCostModel | None = None,
        registry: OpenOpsRegistry | None = None,
    ) -> None:
        if backend.database_path == ":memory:":
            raise ValueError("database evolution requires a file-backed DuckDB database")
        self.backend = backend
        self.database_context = database_context
        self.workload_context = workload_context
        self.budgets = dict(
            budgets
            or {"apply_ms": 60_000.0, "storage_mb": 512.0, "pressure_ms": 60_000.0}
        )
        self.advisor_settings = advisor_settings
        self.replay_repetitions = max(1, replay_repetitions)
        self.construction_cost_model = construction_cost_model or ConstructionCostModel()
        self.registry = registry or default_registry()
        self._estimator_connection = duckdb.connect(str(self.backend.database_path))
        self.route_estimator = DuckDBRouteLatencyEstimator(self._estimator_connection)
        self.backend.connection.execute("CHECKPOINT")
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="logicdb-evolution")
        self._publication_lock = Lock()

    def submit(self, *, extra_advisors: Iterable[CandidateAdvisor] = ()) -> Future[EvolutionRound]:
        return self._executor.submit(self.prepare, extra_advisors=tuple(extra_advisors))

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        self._estimator_connection.close()

    def _profile(
        self,
    ) -> tuple[
        list[dict[str, Any]],
        tuple[DataAccessFootprint, ...],
        dict[str, str],
        dict[str, int],
        dict[str, int],
    ]:
        trace = self.workload_context.evolution_records()
        records = [
            record
            for record in trace
            if bool(record.get("validated", False))
        ]
        individual = build_data_access_footprints(records, dialect="duckdb")
        footprints = aggregate_data_access_footprints(individual)
        sql_by_fingerprint = {
            footprint.sql_fingerprint: _record_sql(record)
            for footprint, record in zip(individual, records)
            if footprint.sql_fingerprint and _record_sql(record)
        }
        sql_by_unit = {
            footprint.unit_id: sql_by_fingerprint.get(footprint.sql_fingerprint, "")
            for footprint in footprints
        }
        frequencies = {footprint.unit_id: footprint.frequency for footprint in footprints}
        trace_summary = {
            "attempted_units": len(trace),
            "validated_units": len(records),
            "failed_units": len(trace) - len(records),
            "analytical_evidence_units": sum(
                int(bool(record.get("analytical_evidence"))) for record in trace
            ),
        }
        return records, footprints, sql_by_unit, frequencies, trace_summary

    def _estimate_candidates(
        self,
        candidates: Sequence[OpenOpsAction],
        records: Sequence[Mapping[str, Any]],
    ) -> None:
        observed = {
            index: float(record.get("elapsed_ms", 0.0) or 0.0)
            for index, record in enumerate(records)
        }
        self.route_estimator.prepare(
            records,
            observed,
            start_idx=len(records),
            window_queries=max(1, len(records)),
        )
        family_name = {
            "schema_layout": "layout",
            "index": "index",
            "reusable_computation": "reusable",
        }
        for action in candidates:
            candidate = dict(action.arguments)
            table = str(candidate.get("table", ""))
            table_meta = self.route_estimator.table_metadata(table) if table else {}
            if action.family.value == "index":
                candidate["cols"] = list(candidate.get("columns", ()))
                action.estimated_storage_mb = max(
                    0.01, 0.15 * float(table_meta.get("size_mb", 0.0))
                )
                action.metadata["construction_input_mb"] = float(
                    table_meta.get("size_mb", 0.0)
                )
            elif action.family.value == "schema_layout":
                candidate["op"] = "CLUSTER_SORT"
                candidate["keys"] = list(candidate.get("order_by", ()))
                action.metadata["construction_input_mb"] = float(
                    table_meta.get("size_mb", 0.0)
                )
            else:
                candidate["estimated_size_mb"] = max(
                    float(action.estimated_storage_mb),
                    float(action.metadata.get("estimated_size_mb", 0.0) or 0.0),
                )
                candidate["replacement_scope"] = action.metadata.get(
                    "replacement_scope", "unit"
                )
                candidate["replaces_unit_ids"] = list(
                    action.metadata.get("replaces_unit_ids", ())
                )
            request_keys = {
                str(value) for value in action.metadata.get("request_keys", ())
            }
            indices = [
                index
                for index, record in enumerate(records)
                if not request_keys or str(record.get("request_id")) in request_keys
            ]
            estimate = estimate_workload_benefit(
                self.route_estimator,
                family_name[action.family.value],
                records,
                observed,
                candidate,
                unit_indices=indices,
            )
            action.proposed_gain_ms = float(estimate.saving_ms)
            action.metadata["workload_benefit_ms"] = float(estimate.saving_ms)
            action.metadata["benefit_source"] = "calibrated_route_cost"
            route_estimate = estimate.as_dict()
            route_estimate.pop("units", None)
            action.metadata["route_estimate"] = route_estimate
            self.construction_cost_model.annotate(action)

    def _admissible_candidates(
        self, candidates: Sequence[OpenOpsAction]
    ) -> tuple[OpenOpsAction, ...]:
        surface = self.registry.project(OperationMode.EVOLVE, self.backend.capabilities)
        accepted: list[OpenOpsAction] = []
        for action in candidates:
            contract = surface.contracts.get(action.operation_name())
            if contract is None or contract.family != action.family:
                continue
            if contract.validate_arguments(action.arguments, surface.capabilities):
                continue
            if not action.scope:
                action.scope = contract.project_scope(action.arguments)
            accepted.append(action)
        return tuple(accepted)

    @staticmethod
    def _action_route_maps(
        actions: Sequence[OpenOpsAction],
    ) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        action_objects: dict[str, list[str]] = {}
        bypass_units: dict[str, list[str]] = {}
        for action in actions:
            table = action.arguments.get("table")
            sources = action.arguments.get("source_tables", [])
            if action.operation_name().startswith("create_artifact"):
                bypass_units[action.action_id] = [
                    str(value) for value in action.metadata.get("bypass_units", [])
                ]
            else:
                action_objects[action.action_id] = (
                    [str(table)] if table else [str(value) for value in sources]
                )
        return action_objects, bypass_units

    @staticmethod
    def _catalog(database: DatabaseContext) -> Dict[str, Any]:
        return {
            "schema_epoch": database.state.schema_version,
            "tables": {name: {} for name in database.schema},
            "reusable_computations": {
                item.name: dict(item.definition)
                for item in database.state.published_objects.values()
                if item.family == "reusable_computation"
            },
        }

    @staticmethod
    def _candidate_sql(
        actions: Sequence[OpenOpsAction],
        sql_by_unit: Mapping[str, str],
    ) -> dict[str, str]:
        resolved = dict(sql_by_unit)
        for action in actions:
            if not action.operation_name().startswith("create_artifact"):
                continue
            relation = quote_identifier(str(action.arguments["name"]))
            for unit_id in action.metadata.get("bypass_units", []):
                resolved[str(unit_id)] = f"SELECT * FROM {relation}"
        return resolved

    def _measure(
        self,
        target: DuckDBPrivateTarget,
        footprints: Sequence[DataAccessFootprint],
        sql_by_unit: Mapping[str, str],
        actions: Sequence[OpenOpsAction],
    ) -> tuple[ReplayOutcome, ...]:
        return compare_sql_routes(
            (footprint.unit_id for footprint in footprints),
            sql_by_unit,
            self._candidate_sql(actions, sql_by_unit),
            baseline_connection=target.baseline,
            candidate_connection=target.candidate,
            repetitions=self.replay_repetitions,
        )

    @staticmethod
    def _positive_continuation(
        replay: Sequence[ReplayOutcome], frequencies: Mapping[str, int]
    ) -> bool:
        return bool(replay) and all(
            item.result_equal and item.within_timing_envelope for item in replay
        ) and sum(
            item.saving_ms * max(1, frequencies.get(item.unit_id, 1)) for item in replay
        ) > 0.0

    def prepare(self, *, extra_advisors: Iterable[CandidateAdvisor] = ()) -> EvolutionRound:
        advisor_started = time.perf_counter()
        base_state_version = self.database_context.state.version
        base_schema_version = self.database_context.state.schema_version
        records, footprints, sql_by_unit, frequencies, trace_summary = self._profile()
        advisors: list[CandidateAdvisor] = [
            LayoutAdvisor(self.advisor_settings),
            IndexAdvisor(self.advisor_settings),
            ReusableComputationAdvisor(sql_by_unit, self.advisor_settings),
            *extra_advisors,
        ]
        candidates = self._admissible_candidates(launch_advisors(advisors, footprints))
        for action in candidates:
            action.metadata["trace_summary"] = dict(trace_summary)
        self._estimate_candidates(candidates, records)
        advisor_ms = (time.perf_counter() - advisor_started) * 1000.0
        selection_started = time.perf_counter()
        plan = build_evolution_plan(
            candidates,
            current_catalog=self._catalog(self.database_context),
            runtime_state={
                "schema_epoch": self.database_context.state.schema_version,
                "governance": {"require_workload_coverage": True, "risk_tolerance": 1.0},
            },
            realization_capabilities={
                "layout_private_incarnation": True,
                "layout_single_incarnation": True,
                "index_on_layout": True,
                "artifact_on_layout": True,
                "index_private_namespace": True,
            },
        )
        action_objects, bypass_units = self._action_route_maps(candidates)
        routes: RouteReachability = compile_access_reachability(
            footprints, action_objects=action_objects, bypass_units=bypass_units
        )
        target = select_target_configuration(plan, budgets=self.budgets, routes=routes)
        selected = tuple(plan.actions[action_id] for action_id in target.selected_ids)
        selection_ms = (time.perf_counter() - selection_started) * 1000.0
        planning_ms = advisor_ms + selection_ms
        stage_times = {
            "advisor_generation": advisor_ms,
            "target_selection": selection_ms,
            "private_construction": 0.0,
            "paired_refinement": 0.0,
            "verification_publication": 0.0,
        }
        if not selected:
            return EvolutionRound(
                plan=plan,
                target=target,
                selected_actions=(),
                refined_actions=(),
                replay=(),
                apply_ms=0.0,
                planning_ms=planning_ms,
                private_database=None,
                private_directory=None,
                ready=False,
                reason="no_positive_target",
                stage_times_ms=stage_times,
                stage_counts={
                    "candidates": len(candidates),
                    "selected": 0,
                    "constructed": 0,
                    "refined": 0,
                    "published": 0,
                },
                safeguard_funnel={
                    "candidates": len(candidates),
                    "feasible": len(plan.actions) - len(plan.gate_failures),
                    "selected": 0,
                    "ready": False,
                    "published": False,
                },
                base_state_version=base_state_version,
                base_schema_version=base_schema_version,
            )

        private_target: DuckDBPrivateTarget | None = None
        replay: tuple[ReplayOutcome, ...] = ()
        refined = list(selected)
        removed: list[str] = []
        ready = False
        reason = "private_realization_failed"
        strategy = ""
        try:
            construction_started = time.perf_counter()
            private_target = DuckDBPrivateTarget.create(self.backend.database_path, selected)
            strategy = private_target.plan.strategy
            private_target.apply(selected)
            stage_times["private_construction"] = (
                time.perf_counter() - construction_started
            ) * 1000.0
            for action in selected:
                self.construction_cost_model.observe(
                    action,
                    private_target.action_apply_ms.get(action.action_id, 0.0),
                )
            refinement_started = time.perf_counter()
            replay = self._measure(private_target, footprints, sql_by_unit, refined)
            while refined:
                current_ids = tuple(action.action_id for action in refined)
                decision = choose_harmful_removal(
                    plan,
                    current_ids,
                    replay,
                    frequencies,
                    deletable_ids=(
                        action.action_id for action in refined if action_is_deletable(action)
                    ),
                    selected_provider_edges=target.selected_provider_edges,
                )
                if decision.blocking_action_ids:
                    reason = "harmful_non_deletable_component"
                    refined = []
                    break
                if decision.removal is None:
                    break
                removal_ids = set(decision.removal.action_ids)
                removal = [action for action in refined if action.action_id in removal_ids]
                private_target.remove(removal)
                removed.extend(action.action_id for action in removal)
                refined = [action for action in refined if action.action_id not in removal_ids]
                replay = self._measure(private_target, footprints, sql_by_unit, refined)
            stage_times["paired_refinement"] = (
                time.perf_counter() - refinement_started
            ) * 1000.0
            verification_started = time.perf_counter()
            ready = bool(refined) and self._positive_continuation(replay, frequencies)
            if ready:
                reason = "validated_positive_continuation"
            elif reason != "harmful_non_deletable_component":
                reason = "nonpositive_or_invalid_replay"
            stage_times["verification_publication"] = (
                time.perf_counter() - verification_started
            ) * 1000.0
        except Exception as exc:
            replay = ()
            refined = []
            reason = f"private_realization_failed:{exc}"
        finally:
            if private_target is not None:
                private_target.close(retain_files=ready)

        return EvolutionRound(
            plan=plan,
            target=target,
            selected_actions=selected,
            refined_actions=tuple(refined),
            replay=tuple(replay),
            apply_ms=private_target.apply_ms if private_target is not None else 0.0,
            planning_ms=planning_ms,
            private_database=private_target.database_path if ready and private_target else None,
            private_directory=private_target.directory if ready and private_target else None,
            ready=ready,
            reason=reason,
            stage_times_ms=stage_times,
            stage_counts={
                "candidates": len(candidates),
                "selected": len(selected),
                "constructed": len(selected) if private_target is not None else 0,
                "refined": len(refined),
                "replay_classes": len(replay),
                "removed": len(removed),
                "published": 0,
            },
            safeguard_funnel={
                "candidates": len(candidates),
                "feasible": len(plan.actions) - len(plan.gate_failures),
                "selected": len(selected),
                "constructed": len(selected) if private_target is not None else 0,
                "result_equivalent_classes": sum(
                    int(item.result_equal) for item in replay
                ),
                "nonregressing_classes": sum(
                    int(item.within_timing_envelope) for item in replay
                ),
                "positive_aggregate": bool(replay) and sum(
                    item.saving_ms * max(1, frequencies.get(item.unit_id, 1))
                    for item in replay
                ) > 0.0,
                "refined": len(refined),
                "ready": ready,
                "published": False,
            },
            base_state_version=base_state_version,
            base_schema_version=base_schema_version,
            realization_strategy=strategy,
            removed_action_ids=tuple(removed),
        )

    @staticmethod
    def _discard_private(round_: EvolutionRound) -> None:
        discard_private_target(round_.private_directory)
        round_.private_directory = None
        round_.private_database = None

    def discard(self, round_: EvolutionRound) -> EvolutionRound:
        """Release a measured private target without publishing it."""

        self._discard_private(round_)
        return round_

    def publish(self, round_: EvolutionRound) -> EvolutionRound:
        if not round_.ready or round_.published:
            return round_
        with self._publication_lock:
            state = self.database_context.state
            if not versions_current(
                state_version=state.version,
                schema_version=state.schema_version,
                base_state_version=round_.base_state_version,
                base_schema_version=round_.base_schema_version,
            ):
                round_.ready = False
                round_.reason = "stale_database_state"
                self._discard_private(round_)
                return round_
            try:
                round_.publication_ms = publish_actions_atomically(
                    self.backend.connection,
                    round_.refined_actions,
                )
            except Exception:
                self._discard_private(round_)
                raise
            round_.published = True
            round_.stage_times_ms["verification_publication"] = (
                round_.stage_times_ms.get("verification_publication", 0.0)
                + round_.publication_ms
            )
            round_.stage_counts["published"] = len(round_.refined_actions)
            round_.safeguard_funnel["published"] = True
            self.database_context.state.publish(
                list(describe_published_actions(round_.refined_actions)),
                round_.to_dict(),
                removed_names=(
                    str(action.arguments.get("name") or action.target)
                    for action in round_.refined_actions
                    if action.operation_name().startswith("drop_")
                ),
            )
            self._discard_private(round_)
            self.database_context.schema = self.backend.inspect_schema()
        return round_


__all__ = ["EvolutionRound", "EvolutionService", "ReplayOutcome"]
