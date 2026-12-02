"""Typed operations shared by analytical serving and database evolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple


class ActionFamily(str, Enum):
    """OpenOps families used by the built-in serving and evolution paths."""

    SCHEMA = "schema_layout"
    INDEX = "index"
    REUSABLE = "reusable_computation"
    MANIPULATION = "manipulation"


class OperationMode(str, Enum):
    SERVE = "serve"
    EVOLVE = "evolve"


class EdgeType(str, Enum):
    DEPENDS_ON = "depends_on"
    CONFLICTS_WITH = "conflicts_with"
    GUARD = "guard"


def _number(mapping: Mapping[str, Any], names: Iterable[str]) -> Optional[float]:
    for name in names:
        if name not in mapping:
            continue
        try:
            value = float(mapping[name])
        except (TypeError, ValueError):
            continue
        if value == value:
            return value
    return None


@dataclass(frozen=True)
class OperationContract:
    """Typed authority and feedback boundary for one OpenOps operation."""

    operation: str
    family: ActionFamily
    modes: frozenset[OperationMode]
    required_capabilities: frozenset[str] = frozenset()
    state_changing: bool = False
    argument_schema: Mapping[str, str] = field(default_factory=dict)
    argument_capabilities: Mapping[str, frozenset[str]] = field(default_factory=dict)
    required_arguments: frozenset[str] = frozenset()
    one_of_arguments: tuple[frozenset[str], ...] = ()
    scope_schema: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    observation_schema: Mapping[str, str] = field(default_factory=dict)
    effect: str = "read_only"
    guard: str = "validate_observation"

    def supports(self, mode: OperationMode, capabilities: Set[str]) -> bool:
        return mode in self.modes and self.required_capabilities <= capabilities

    def validate_arguments(
        self,
        arguments: Mapping[str, Any],
        capabilities: Iterable[str] | None = None,
    ) -> tuple[str, ...]:
        errors: list[str] = []
        available = set(capabilities) if capabilities is not None else None
        missing = sorted(self.required_arguments - set(arguments))
        if missing:
            errors.append("missing:" + ",".join(missing))
        for alternatives in self.one_of_arguments:
            if not any(name in arguments and arguments[name] is not None for name in alternatives):
                errors.append("one_of:" + ",".join(sorted(alternatives)))
        unknown = sorted(set(arguments) - set(self.argument_schema))
        if unknown:
            errors.append("unknown:" + ",".join(unknown))
        for name, value in arguments.items():
            declared = self.argument_schema.get(name)
            if declared and not _matches_type(value, declared):
                errors.append(f"type:{name}:{declared}")
            required = self.argument_capabilities.get(name, frozenset())
            if available is not None and not required <= available:
                errors.append(
                    f"capability:{name}:" + ",".join(sorted(required - available))
                )
        return tuple(errors)

    def project_scope(self, arguments: Mapping[str, Any]) -> Dict[str, tuple[str, ...]]:
        scope: Dict[str, tuple[str, ...]] = {}
        for role, names in self.scope_schema.items():
            values: list[str] = []
            for name in names:
                value = arguments.get(name)
                if isinstance(value, (list, tuple, set, frozenset)):
                    values.extend(str(item) for item in value if str(item))
                elif value not in (None, ""):
                    values.append(str(value))
            if values:
                scope[role] = tuple(dict.fromkeys(values))
        return scope

    def to_dict(self, capabilities: Iterable[str] | None = None) -> Dict[str, Any]:
        available = set(capabilities) if capabilities is not None else None
        visible_arguments = {
            name: declared
            for name, declared in self.argument_schema.items()
            if available is None
            or self.argument_capabilities.get(name, frozenset()) <= available
        }
        return {
            "operation": self.operation,
            "family": self.family.value,
            "modes": sorted(mode.value for mode in self.modes),
            "preconditions": {
                "capabilities": sorted(self.required_capabilities),
                "required_arguments": sorted(self.required_arguments),
                "one_of_arguments": [
                    sorted(name for name in group if name in visible_arguments)
                    for group in self.one_of_arguments
                ],
                "argument_capabilities": {
                    name: sorted(required)
                    for name, required in self.argument_capabilities.items()
                    if name in visible_arguments
                },
            },
            "arguments": visible_arguments,
            "scope": {key: list(value) for key, value in self.scope_schema.items()},
            "effect": self.effect,
            "observation": dict(self.observation_schema),
            "guard": self.guard,
            "state_changing": self.state_changing,
        }


def _matches_type(value: Any, declared: str) -> bool:
    normalized = declared.strip().lower()
    if normalized.endswith("?"):
        if value is None:
            return True
        normalized = normalized[:-1]
    if normalized == "str":
        return isinstance(value, str)
    if normalized == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if normalized in {"float", "number"}:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if normalized == "bool":
        return isinstance(value, bool)
    if normalized in {"object", "mapping"}:
        return isinstance(value, Mapping)
    if normalized == "list":
        return isinstance(value, (list, tuple))
    if normalized.startswith("list[") and normalized.endswith("]"):
        if not isinstance(value, (list, tuple)):
            return False
        item_type = normalized[5:-1]
        return all(_matches_type(item, item_type) for item in value)
    return True


@dataclass
class OpenOpsAction:
    """Canonical candidate or serving action.

    Advisors propose actions and supporting evidence. Route costing, graph
    compilation, and private measurement decide whether an action is selected
    and publishable.
    """

    action_id: str
    family: ActionFamily
    operation: str
    target: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    scope: Dict[str, tuple[str, ...]] = field(default_factory=dict)
    proposed_gain_ms: float = 0.0
    proposed_quality_gain_ms: float = 0.0
    proposed_serving_gain_ms: float = 0.0
    proposed_exec_gain_ms: float = 0.0
    estimated_apply_ms: float = 0.0
    estimated_storage_mb: float = 0.0
    estimated_pressure_ms: float = 0.0
    risk_score: float = 0.0
    schema_epoch: Optional[int] = None
    estimated_cpu_ms: float = 0.0
    estimated_io_mb: float = 0.0
    estimated_memory_mb: float = 0.0
    is_heavy: bool = False
    depends_on: List[str] = field(default_factory=list)
    conflicts_with: List[str] = field(default_factory=list)
    resource_tags: Set[str] = field(default_factory=set)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def operation_name(self) -> str:
        return self.operation.split("(", 1)[0].strip() or self.operation

    def effective_scope(self) -> Dict[str, tuple[str, ...]]:
        if self.scope:
            return {
                str(role): tuple(str(value) for value in values)
                for role, values in self.scope.items()
            }
        return {"target": (self.target,)} if self.target else {}

    def total_proposed_gain_ms(self) -> float:
        parts = (
            self.proposed_quality_gain_ms,
            self.proposed_serving_gain_ms,
            self.proposed_exec_gain_ms,
        )
        if any(abs(value) > 0.0 for value in parts):
            return sum(float(value) for value in parts)
        return float(self.proposed_gain_ms)

    def benefit_cost_breakdown(
        self,
        *,
        storage_weight_ms_per_mb: float = 0.0,
        pressure_weight: float = 1.0,
    ) -> Dict[str, Any]:
        reuse = _number(
            self.metadata,
            ("evidence_window_reuse_count", "projected_reuse_count"),
        )
        reuse = max(1.0, reuse or 1.0)
        window_benefit = _number(
            self.metadata,
            ("workload_benefit_ms", "window_benefit_ms", "evidence_window_benefit_ms"),
        )
        if window_benefit is None:
            per_use = _number(
                self.metadata,
                ("per_use_gain_ms", "per_query_gain_ms", "single_use_gain_ms"),
            )
            window_benefit = per_use * reuse if per_use is not None else self.total_proposed_gain_ms()
        window_benefit = float(window_benefit)
        apply_cost = max(0.0, float(self.estimated_apply_ms))
        storage_cost = max(0.0, float(storage_weight_ms_per_mb)) * max(
            0.0, float(self.estimated_storage_mb)
        )
        pressure_cost = max(0.0, float(pressure_weight)) * max(
            0.0, float(self.estimated_pressure_ms)
        )
        return {
            "estimate_source": str(
                self.metadata.get("benefit_source")
                or self.metadata.get("estimate_source")
                or "workload_evidence"
            ),
            "observation_window_size": int(
                float(self.metadata.get("observation_window_size", reuse) or reuse)
            ),
            "evidence_window_reuse_count": reuse,
            "per_use_gain_ms": window_benefit / reuse,
            "workload_benefit_ms": window_benefit,
            "apply_cost_ms": apply_cost,
            "storage_cost_ms": storage_cost,
            "pressure_cost_ms": pressure_cost,
            "net_ms": window_benefit - apply_cost - storage_cost - pressure_cost,
        }

    def conservative_net_ms(
        self,
        *,
        storage_weight_ms_per_mb: float = 0.0,
        pressure_weight: float = 1.0,
    ) -> float:
        return float(
            self.benefit_cost_breakdown(
                storage_weight_ms_per_mb=storage_weight_ms_per_mb,
                pressure_weight=pressure_weight,
            )["net_ms"]
        )

    def utility(
        self,
        risk_weight: float = 0.35,
        *,
        storage_weight_ms_per_mb: float = 0.0,
        pressure_weight: float = 1.0,
    ) -> float:
        gain = self.total_proposed_gain_ms()
        return (
            self.conservative_net_ms(
                storage_weight_ms_per_mb=storage_weight_ms_per_mb,
                pressure_weight=pressure_weight,
            )
            - max(0.0, float(self.risk_score)) * risk_weight * abs(gain)
        )

    def to_dict(self, *, risk_weight: float = 0.35) -> Dict[str, Any]:
        return {
            "action_id": self.action_id,
            "family": self.family.value,
            "operation": self.operation_name(),
            "target": self.target,
            "arguments": dict(self.arguments),
            "scope": {
                role: list(values) for role, values in self.effective_scope().items()
            },
            "total_proposed_gain_ms": self.total_proposed_gain_ms(),
            "estimated_apply_ms": self.estimated_apply_ms,
            "estimated_storage_mb": self.estimated_storage_mb,
            "estimated_pressure_ms": self.estimated_pressure_ms,
            "risk_score": self.risk_score,
            "conservative_net_ms": self.conservative_net_ms(),
            "utility": self.utility(risk_weight),
            "schema_epoch": self.schema_epoch,
            "depends_on": list(self.depends_on),
            "conflicts_with": list(self.conflicts_with),
            "resource_tags": sorted(self.resource_tags),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class DAGEdge:
    src: str
    dst: str
    edge_type: EdgeType
    reason: str = ""


@dataclass
class ActionDAG:
    nodes: Dict[str, OpenOpsAction] = field(default_factory=dict)
    edges: List[DAGEdge] = field(default_factory=list)

    def add_node(self, action: OpenOpsAction) -> None:
        self.nodes[action.action_id] = action

    def add_edge(self, edge: DAGEdge) -> None:
        self.edges.append(edge)

    def dependency_edges(self) -> List[DAGEdge]:
        return [edge for edge in self.edges if edge.edge_type == EdgeType.DEPENDS_ON]

    def conflict_pairs(self) -> Set[Tuple[str, str]]:
        return {
            tuple(sorted((edge.src, edge.dst)))
            for edge in self.edges
            if edge.edge_type == EdgeType.CONFLICTS_WITH and edge.src != edge.dst
        }

    def audit_shape(self) -> Dict[str, Any]:
        return {
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "dependency_edges": [
                {"src": edge.src, "dst": edge.dst, "reason": edge.reason}
                for edge in self.dependency_edges()
            ],
            "conflict_pairs": [
                {"a": left, "b": right} for left, right in sorted(self.conflict_pairs())
            ],
        }
