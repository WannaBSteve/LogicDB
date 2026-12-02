"""Capability-aware projection of the OpenOps operation surface."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Mapping

from .actions import ActionFamily, OperationContract, OperationMode


@dataclass(frozen=True)
class OperationSurface:
    mode: OperationMode
    contracts: Mapping[str, OperationContract]
    capabilities: frozenset[str] = frozenset()
    rejected: Mapping[str, str] = field(default_factory=dict)

    def operation_names(self) -> list[str]:
        return sorted(self.contracts)

    def model_schema(self) -> list[Dict[str, Any]]:
        return [
            self.contracts[name].to_dict(self.capabilities)
            for name in sorted(self.contracts)
        ]


class OpenOpsRegistry:
    def __init__(self, contracts: Iterable[OperationContract] = ()) -> None:
        self._contracts: Dict[str, OperationContract] = {}
        for contract in contracts:
            self.register(contract)

    def register(self, contract: OperationContract) -> None:
        if not contract.operation or contract.operation in self._contracts:
            raise ValueError(f"invalid or duplicate operation: {contract.operation!r}")
        self._contracts[contract.operation] = contract

    def get(self, operation: str) -> OperationContract:
        try:
            return self._contracts[operation]
        except KeyError as exc:
            raise KeyError(f"unregistered OpenOps operation: {operation}") from exc

    def contracts(
        self,
        *,
        family: ActionFamily | None = None,
        mode: OperationMode | None = None,
    ) -> tuple[OperationContract, ...]:
        return tuple(
            contract
            for _, contract in sorted(self._contracts.items())
            if (family is None or contract.family == family)
            and (mode is None or mode in contract.modes)
        )

    def extend(self, contracts: Iterable[OperationContract]) -> "OpenOpsRegistry":
        combined = OpenOpsRegistry(self.contracts())
        for contract in contracts:
            combined.register(contract)
        return combined

    def project(
        self,
        mode: OperationMode,
        capabilities: Iterable[str],
        *,
        disabled_families: Iterable[ActionFamily] = (),
    ) -> OperationSurface:
        available = set(capabilities)
        disabled = set(disabled_families)
        kept: Dict[str, OperationContract] = {}
        rejected: Dict[str, str] = {}
        for name, contract in sorted(self._contracts.items()):
            if contract.family in disabled:
                rejected[name] = "family_disabled"
            elif mode not in contract.modes:
                rejected[name] = "mode_not_supported"
            elif not contract.required_capabilities <= available:
                missing = sorted(contract.required_capabilities - available)
                rejected[name] = "missing_capability:" + ",".join(missing)
            else:
                kept[name] = contract
        return OperationSurface(
            mode=mode,
            contracts=kept,
            capabilities=frozenset(available),
            rejected=rejected,
        )


def default_registry() -> OpenOpsRegistry:
    serve = frozenset({OperationMode.SERVE})
    evolve = frozenset({OperationMode.EVOLVE})
    contracts = [
        OperationContract(
            operation="inspect",
            family=ActionFamily.MANIPULATION,
            modes=serve,
            required_capabilities=frozenset({"schema"}),
            argument_schema={"tables": "list[str]"},
            scope_schema={"read": ("tables",)},
            observation_schema={
                "schema": "object",
                "objects": "list[str]",
                "elapsed_ms": "number",
            },
        ),
        OperationContract(
            operation="schema_link",
            family=ActionFamily.MANIPULATION,
            modes=serve,
            required_capabilities=frozenset({"schema"}),
            argument_schema={"question": "str", "tables": "list[str]", "top_k": "int"},
            scope_schema={"read": ("tables",)},
            observation_schema={
                "relations": "object",
                "objects": "list[str]",
                "elapsed_ms": "number",
            },
        ),
        OperationContract(
            operation="execute",
            family=ActionFamily.MANIPULATION,
            modes=serve,
            required_capabilities=frozenset({"query"}),
            argument_schema={"sql": "str", "program": "object", "tables": "list[str]"},
            argument_capabilities={"program": frozenset({"program"})},
            one_of_arguments=(frozenset({"sql", "program"}),),
            scope_schema={"read": ("tables",)},
            observation_schema={
                "columns": "list[str]",
                "rows": "list",
                "objects": "list[str]",
                "structures": "list[str]",
                "result_digest": "str",
                "elapsed_ms": "number",
            },
        ),
        OperationContract(
            operation="validate",
            family=ActionFamily.MANIPULATION,
            modes=serve,
            required_capabilities=frozenset({"query"}),
            argument_schema={"sql": "str", "checks": "object", "tables": "list[str]"},
            required_arguments=frozenset({"sql"}),
            scope_schema={"read": ("tables",)},
            observation_schema={
                "check_results": "object",
                "objects": "list[str]",
                "result_digest": "str",
                "elapsed_ms": "number",
            },
        ),
        OperationContract(
            operation="reorganize_layout",
            family=ActionFamily.SCHEMA,
            modes=evolve,
            required_capabilities=frozenset({"private_realization", "layout"}),
            state_changing=True,
            argument_schema={
                "table": "str",
                "order_by": "list[str]",
                "layout": "str",
            },
            required_arguments=frozenset({"table", "order_by"}),
            scope_schema={"read": ("table",), "replace": ("table",)},
            observation_schema={
                "table": "str",
                "schema_version": "int",
                "construction_ms": "number",
                "storage_mb": "number",
                "validation": "object",
            },
            effect="replace_physical_table",
            guard="result_equivalence_and_positive_measurement",
        ),
        OperationContract(
            operation="ingest",
            family=ActionFamily.SCHEMA,
            modes=evolve,
            required_capabilities=frozenset({"private_realization", "layout"}),
            state_changing=True,
            argument_schema={"source": "str", "table": "str", "format": "str"},
            required_arguments=frozenset({"source", "table"}),
            scope_schema={"read": ("source",), "create": ("table",)},
            observation_schema={
                "table": "str",
                "rows": "int",
                "schema": "object",
                "schema_version": "int",
                "construction_ms": "number",
                "storage_mb": "number",
                "validation": "object",
            },
            effect="add_managed_relation",
            guard="schema_and_result_validation",
        ),
        OperationContract(
            operation="build_index",
            family=ActionFamily.INDEX,
            modes=evolve,
            required_capabilities=frozenset({"private_realization", "index"}),
            state_changing=True,
            argument_schema={"name": "str", "table": "str", "columns": "list[str]"},
            required_arguments=frozenset({"name", "table", "columns"}),
            scope_schema={"read": ("table",), "create": ("name",)},
            observation_schema={
                "index": "str",
                "construction_ms": "number",
                "storage_mb": "number",
                "validation": "object",
            },
            effect="create_access_path",
            guard="result_equivalence_and_positive_measurement",
        ),
        OperationContract(
            operation="drop_index",
            family=ActionFamily.INDEX,
            modes=evolve,
            required_capabilities=frozenset({"private_realization", "index"}),
            state_changing=True,
            argument_schema={"name": "str"},
            required_arguments=frozenset({"name"}),
            scope_schema={"remove": ("name",)},
            observation_schema={
                "index": "str",
                "removal_ms": "number",
                "storage_delta_mb": "number",
                "validation": "object",
            },
            effect="remove_access_path",
            guard="result_equivalence_and_non_regression",
        ),
        OperationContract(
            operation="create_artifact",
            family=ActionFamily.REUSABLE,
            modes=evolve,
            required_capabilities=frozenset({"private_realization", "reusable_computation"}),
            state_changing=True,
            argument_schema={
                "name": "str",
                "sql": "str",
                "source_tables": "list[str]",
                "result_grain": "list[str]",
                "freshness": "object",
            },
            required_arguments=frozenset({"name", "sql"}),
            scope_schema={"read": ("source_tables",), "create": ("name",)},
            observation_schema={
                "artifact": "str",
                "analytical_scope": "object",
                "result_grain": "list[str]",
                "source_lineage": "list[str]",
                "freshness": "object",
                "construction_ms": "number",
                "storage_mb": "number",
                "validation": "object",
            },
            effect="materialize_reusable_computation",
            guard="result_equivalence_and_positive_measurement",
        ),
        OperationContract(
            operation="drop_artifact",
            family=ActionFamily.REUSABLE,
            modes=evolve,
            required_capabilities=frozenset({"private_realization", "reusable_computation"}),
            state_changing=True,
            argument_schema={"name": "str"},
            required_arguments=frozenset({"name"}),
            scope_schema={"remove": ("name",)},
            observation_schema={
                "artifact": "str",
                "removal_ms": "number",
                "storage_delta_mb": "number",
                "validation": "object",
            },
            effect="remove_reusable_computation",
            guard="result_equivalence_and_non_regression",
        ),
    ]
    return OpenOpsRegistry(contracts)

