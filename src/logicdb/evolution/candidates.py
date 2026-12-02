"""Family-specific candidate generation from validated workload evidence."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Protocol, Sequence

from logicdb.llm.base import StructuredModel
from logicdb.openops import (
    ActionFamily,
    OpenOpsAction,
    OpenOpsRegistry,
    OperationMode,
    default_registry,
)

from .workload import DataAccessFootprint


def _identifier(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_]+", "_", value).strip("_").lower()
    return value[:48] or "object"


def _short_id(prefix: str, payload: str) -> str:
    return prefix + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]


def _evidence_weight(unit: DataAccessFootprint) -> int:
    return 2 if unit.analytical_evidence else 1


class CandidateAdvisor(Protocol):
    family: ActionFamily

    def propose(self, footprints: Sequence[DataAccessFootprint]) -> Sequence[OpenOpsAction]: ...


@dataclass(frozen=True)
class AdvisorSettings:
    min_frequency: int = 2
    max_candidates: int = 8
    default_apply_ms: float = 5.0
    default_storage_mb: float = 1.0


class IndexAdvisor:
    family = ActionFamily.INDEX

    def __init__(self, settings: AdvisorSettings = AdvisorSettings()) -> None:
        self.settings = settings

    def propose(self, footprints: Sequence[DataAccessFootprint]) -> Sequence[OpenOpsAction]:
        support: dict[tuple[str, str], list[DataAccessFootprint]] = defaultdict(list)
        for unit in footprints:
            columns = tuple(dict.fromkeys(unit.predicate_columns + unit.join_columns))
            for access in unit.accesses:
                if access.source_kind != "base":
                    continue
                for column in columns:
                    bare = column.rsplit(".", 1)[-1]
                    if "." not in column or column.rsplit(".", 1)[0] == access.object_name:
                        support[(access.object_name, bare)].append(unit)
        ranked = sorted(
            support.items(),
            key=lambda item: (
                -sum(unit.frequency * _evidence_weight(unit) for unit in item[1]),
                item[0],
            ),
        )
        result = []
        for (table, column), units in ranked:
            frequency = sum(unit.frequency for unit in units)
            if frequency < self.settings.min_frequency:
                continue
            unit_ids = sorted({unit.unit_id for unit in units})
            priority = sum(
                unit.observed_cost_ms * unit.frequency * _evidence_weight(unit)
                for unit in units
            )
            action_id = _short_id("idx_", f"{table}:{column}")
            result.append(
                OpenOpsAction(
                    action_id=action_id,
                    family=self.family,
                    operation="build_index",
                    target=table,
                    arguments={
                        "table": table,
                        "columns": [column],
                        "name": f"logicdb_{_identifier(table)}_{_identifier(column)}_idx",
                    },
                    scope={
                        "read": (table,),
                        "create": (
                            f"logicdb_{_identifier(table)}_{_identifier(column)}_idx",
                        ),
                    },
                    proposed_gain_ms=0.0,
                    estimated_apply_ms=self.settings.default_apply_ms,
                    estimated_storage_mb=self.settings.default_storage_mb,
                    metadata={
                        "coverage": unit_ids,
                        "workload_units": unit_ids,
                        "request_keys": sorted(
                            {
                                key
                                for unit in units
                                for key in unit.member_request_keys
                            }
                        ),
                        "candidate_priority": priority,
                        "workload_benefit_ms": 0.0,
                        "evidence_window_reuse_count": frequency,
                        "benefit_source": "pending_route_estimate",
                        "analytical_evidence_units": sum(
                            int(unit.analytical_evidence) for unit in units
                        ),
                    },
                )
            )
            if len(result) >= self.settings.max_candidates:
                break
        return result


class LayoutAdvisor:
    family = ActionFamily.SCHEMA

    def __init__(self, settings: AdvisorSettings = AdvisorSettings()) -> None:
        self.settings = settings

    def propose(self, footprints: Sequence[DataAccessFootprint]) -> Sequence[OpenOpsAction]:
        roles: dict[str, Counter[str]] = defaultdict(Counter)
        units_by_table: dict[str, list[DataAccessFootprint]] = defaultdict(list)
        for unit in footprints:
            columns = unit.grouping_columns + unit.ordering_columns + unit.predicate_columns
            for table in unit.base_objects:
                units_by_table[table].append(unit)
                for column in columns:
                    if "." not in column or column.rsplit(".", 1)[0] == table:
                        roles[table][column.rsplit(".", 1)[-1]] += (
                            unit.frequency * _evidence_weight(unit)
                        )
        result = []
        for table in sorted(roles):
            order_by = [name for name, _ in roles[table].most_common(2)]
            frequency = sum(unit.frequency for unit in units_by_table[table])
            if not order_by or frequency < self.settings.min_frequency:
                continue
            units = sorted({unit.unit_id for unit in units_by_table[table]})
            priority = sum(
                unit.observed_cost_ms * unit.frequency * _evidence_weight(unit)
                for unit in units_by_table[table]
            )
            result.append(
                OpenOpsAction(
                    action_id=_short_id("layout_", f"{table}:{','.join(order_by)}"),
                    family=self.family,
                    operation="reorganize_layout",
                    target=table,
                    arguments={"table": table, "order_by": order_by, "layout": "cluster"},
                    scope={"read": (table,), "replace": (table,)},
                    proposed_gain_ms=0.0,
                    estimated_apply_ms=self.settings.default_apply_ms * 2,
                    estimated_storage_mb=self.settings.default_storage_mb * 2,
                    metadata={
                        "coverage": units,
                        "workload_units": units,
                        "request_keys": sorted(
                            {
                                key
                                for unit in units_by_table[table]
                                for key in unit.member_request_keys
                            }
                        ),
                        "candidate_priority": priority,
                        "workload_benefit_ms": 0.0,
                        "evidence_window_reuse_count": frequency,
                        "benefit_source": "pending_route_estimate",
                        "analytical_evidence_units": sum(
                            int(unit.analytical_evidence)
                            for unit in units_by_table[table]
                        ),
                    },
                )
            )
            if len(result) >= self.settings.max_candidates:
                break
        return result


class ReusableComputationAdvisor:
    family = ActionFamily.REUSABLE

    def __init__(self, sql_by_unit: Mapping[str, str], settings: AdvisorSettings = AdvisorSettings()) -> None:
        self.sql_by_unit = dict(sql_by_unit)
        self.settings = settings

    def propose(self, footprints: Sequence[DataAccessFootprint]) -> Sequence[OpenOpsAction]:
        ranked = sorted(
            (unit for unit in footprints if unit.sql_fingerprint and unit.unit_id in self.sql_by_unit),
            key=lambda unit: (
                -_evidence_weight(unit) * unit.frequency * unit.observed_cost_ms,
                unit.unit_id,
            ),
        )
        result = []
        for unit in ranked:
            if unit.frequency < self.settings.min_frequency:
                continue
            name = "logicdb_artifact_" + unit.unit_id.replace(":", "_")[-16:]
            priority = unit.observed_cost_ms * unit.frequency * _evidence_weight(unit)
            result.append(
                OpenOpsAction(
                    action_id=_short_id("relation_", unit.unit_id),
                    family=self.family,
                    operation="create_artifact",
                    target=name,
                    arguments={
                        "name": name,
                        "sql": self.sql_by_unit[unit.unit_id],
                        "source_tables": list(unit.base_objects),
                    },
                    scope={"read": tuple(unit.base_objects), "create": (name,)},
                    proposed_gain_ms=0.0,
                    estimated_apply_ms=self.settings.default_apply_ms,
                    estimated_storage_mb=self.settings.default_storage_mb,
                    metadata={
                        "coverage": [unit.unit_id],
                        "workload_units": [unit.unit_id],
                        "bypass_units": [unit.unit_id],
                        "request_keys": list(unit.member_request_keys),
                        "replacement_scope": "unit",
                        "replaces_unit_ids": [unit.unit_id],
                        "candidate_priority": priority,
                        "workload_benefit_ms": 0.0,
                        "evidence_window_reuse_count": unit.frequency,
                        "benefit_source": "pending_route_estimate",
                        "analytical_evidence_units": int(unit.analytical_evidence),
                    },
                )
            )
            if len(result) >= self.settings.max_candidates:
                break
        return result


class ModelCandidateAdvisor:
    """Family-specific LLM advisor whose output is recompiled by LogicDB."""

    def __init__(
        self,
        family: ActionFamily,
        model: StructuredModel,
        database_context: Mapping[str, Any],
        *,
        max_candidates: int = 8,
        registry: OpenOpsRegistry | None = None,
        capabilities: Iterable[str] | None = None,
    ) -> None:
        if family == ActionFamily.MANIPULATION:
            raise ValueError("database evolution advisors cannot use the manipulation family")
        self.family = family
        self.model = model
        self.database_context = dict(database_context)
        self.max_candidates = max_candidates
        self.registry = registry or default_registry()
        if capabilities is None:
            capabilities = {
                capability
                for contract in self.registry.contracts(mode=OperationMode.EVOLVE)
                for capability in contract.required_capabilities
            }
        self.capabilities = frozenset(capabilities)

    def propose(self, footprints: Sequence[DataAccessFootprint]) -> Sequence[OpenOpsAction]:
        surface = self.registry.project(OperationMode.EVOLVE, self.capabilities)
        family_contracts = {
            name: contract
            for name, contract in surface.contracts.items()
            if contract.family == self.family
        }
        response = self.model.generate(
            f"advise_{self.family.value}",
            {
                "database_context": self.database_context,
                "execution_units": [unit.to_dict() for unit in footprints],
                "available_openops": [
                    family_contracts[name].to_dict() for name in sorted(family_contracts)
                ],
            },
        )
        raw_candidates = response.get("candidates", [])
        if not isinstance(raw_candidates, list):
            raise ValueError("advisor response candidates must be a list")
        known_units = {unit.unit_id for unit in footprints}
        result = []
        for position, raw in enumerate(raw_candidates[: self.max_candidates]):
            if not isinstance(raw, Mapping):
                continue
            operation = str(raw.get("operation") or "")
            proposal = raw.get("proposed_improvement_ms", raw.get("proposed_improvement", 0.0))
            arguments = raw.get("arguments", {})
            support = [
                str(value)
                for value in raw.get("supporting_units", [])
                if str(value) in known_units
            ]
            operation_name = operation.split("(", 1)[0].strip()
            contract = family_contracts.get(operation_name)
            if (
                contract is None
                or not isinstance(arguments, Mapping)
                or not support
                or contract.validate_arguments(arguments, surface.capabilities)
            ):
                continue
            try:
                proposal_ms = float(proposal)
            except (TypeError, ValueError):
                proposal_ms = 0.0
            action_id = str(raw.get("id") or _short_id("llm_", f"{self.family}:{position}:{raw}"))
            result.append(
                OpenOpsAction(
                    action_id=action_id,
                    family=self.family,
                    operation=operation_name,
                    target=str(raw.get("target") or arguments.get("table") or arguments.get("name") or ""),
                    arguments=dict(arguments),
                    scope=contract.project_scope(arguments),
                    proposed_gain_ms=proposal_ms,
                    estimated_apply_ms=max(0.0, float(raw.get("apply_ms", 0.0) or 0.0)),
                    estimated_storage_mb=max(0.0, float(raw.get("storage_mb", 0.0) or 0.0)),
                    metadata={
                        "coverage": support,
                        "workload_units": support,
                        "workload_benefit_ms": proposal_ms,
                        "benefit_source": "advisor_proposed_improvement",
                        "advisor_evidence": raw.get("evidence", []),
                    },
                )
            )
        return result


def launch_advisors(
    advisors: Iterable[CandidateAdvisor],
    footprints: Sequence[DataAccessFootprint],
) -> tuple[OpenOpsAction, ...]:
    """Run independent family advisors concurrently, then merge deterministically."""

    advisor_list = list(advisors)
    with ThreadPoolExecutor(max_workers=max(1, len(advisor_list))) as pool:
        batches = list(pool.map(lambda advisor: advisor.propose(footprints), advisor_list))
    by_id = {action.action_id: action for batch in batches for action in batch}
    return tuple(by_id[action_id] for action_id in sorted(by_id))


__all__ = [
    "AdvisorSettings",
    "CandidateAdvisor",
    "IndexAdvisor",
    "LayoutAdvisor",
    "ModelCandidateAdvisor",
    "ReusableComputationAdvisor",
    "launch_advisors",
]
