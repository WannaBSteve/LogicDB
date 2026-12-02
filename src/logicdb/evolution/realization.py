"""Capability-based planning for private physical realization.

The planner separates an algorithmic requirement (real, isolated measurement)
from one backend mechanism.  It contains no workload-benefit heuristic: the
decision depends only on action semantics and backend capabilities.
"""

from __future__ import annotations

import re
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import FrozenSet, Iterable, Sequence, Tuple

import duckdb

from logicdb.backends.duckdb import quote_identifier
from logicdb.openops import OpenOpsAction

TRANSACTIONAL_TARGET = "transactional_target"
TRANSACTIONAL_INCREMENTAL_TARGET = "transactional_incremental_target"
SELECTIVE_PRIVATE_COPY = "selective_private_copy"


def _quote_literal(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


@dataclass(frozen=True)
class PrivateRealizationCapabilities:
    backend: str
    version: str
    private_transactional_ddl: bool
    in_transaction_drop: bool
    durable_transactional_catalog: bool
    uncommitted_physical_index_leaks_across_connections: bool = False
    transactional_external_layout: bool = False
    copy_on_write_snapshot: bool = False


@dataclass(frozen=True)
class PrivateRealizationRequest:
    action_families: Tuple[str, ...]
    external_state: bool = False

    @classmethod
    def from_families(
        cls,
        families: Iterable[str],
        *,
        external_state: bool = False,
    ) -> "PrivateRealizationRequest":
        return cls(
            action_families=tuple(str(family) for family in families),
            external_state=bool(external_state),
        )

    @property
    def family_set(self) -> FrozenSet[str]:
        return frozenset(self.action_families)

    @property
    def member_count(self) -> int:
        return len(self.action_families)


@dataclass(frozen=True)
class PrivateRealizationPlan:
    strategy: str
    reason: str
    zero_extra_relation_copy: bool
    real_measurement: bool = True
    build_bound: str = "at_most_once_per_attempted_action"
    measurement_protocol: str = "prestage_reference_poststage_candidate"


def choose_private_realization(
    capabilities: PrivateRealizationCapabilities,
    request: PrivateRealizationRequest,
) -> PrivateRealizationPlan:
    """Choose the cheapest mechanism that preserves real isolated measurement."""

    families = request.family_set
    if request.member_count == 0:
        raise ValueError("private realization requires at least one action")
    transactional = bool(
        capabilities.private_transactional_ddl
        and capabilities.in_transaction_drop
        and capabilities.durable_transactional_catalog
    )
    external = bool(request.external_state or "layout" in families)

    if (
        transactional
        and not external
        and request.member_count == 1
        and families == {"index"}
    ):
        return PrivateRealizationPlan(
            strategy=TRANSACTIONAL_TARGET,
            reason="single_catalog_index_with_private_transactional_ddl",
            zero_extra_relation_copy=True,
        )

    if (
        transactional
        and not external
        and families.issubset({"index", "reusable_computation"})
    ):
        return PrivateRealizationPlan(
            strategy=TRANSACTIONAL_INCREMENTAL_TARGET,
            reason="catalog_target_supports_private_incremental_apply_and_drop",
            zero_extra_relation_copy=True,
        )

    if (
        external
        and capabilities.copy_on_write_snapshot
        and capabilities.transactional_external_layout
    ):
        return PrivateRealizationPlan(
            strategy="copy_on_write_private_snapshot",
            reason="external_state_has_atomic_copy_on_write_snapshot",
            zero_extra_relation_copy=True,
        )

    return PrivateRealizationPlan(
        strategy=SELECTIVE_PRIVATE_COPY,
        reason=(
            "external_state_requires_private_incarnation"
            if external
            else "backend_lacks_private_transactional_ddl"
        ),
        zero_extra_relation_copy=False,
    )


def duckdb_private_realization_capabilities(
    version: str,
) -> PrivateRealizationCapabilities:
    """Return the capabilities exercised by the DuckDB realization adapter."""

    numbers = tuple(
        int(value) for value in re.findall(r"\d+", str(version))[:3]
    )
    normalized = numbers + (0,) * (3 - len(numbers))
    transactional = normalized >= (1, 4, 0)
    return PrivateRealizationCapabilities(
        backend="duckdb",
        version=str(version),
        private_transactional_ddl=transactional,
        in_transaction_drop=transactional,
        durable_transactional_catalog=transactional,
        uncommitted_physical_index_leaks_across_connections=transactional,
        transactional_external_layout=False,
        # Snapshot support depends on the deployment filesystem.
        copy_on_write_snapshot=False,
    )


def apply_openops_action(
    connection: duckdb.DuckDBPyConnection,
    action: OpenOpsAction,
) -> None:
    """Apply one compiled physical action to a DuckDB incarnation."""

    if action.operation_name().startswith("build_index"):
        name = quote_identifier(str(action.arguments["name"]))
        table = quote_identifier(str(action.arguments["table"]))
        columns = ", ".join(
            quote_identifier(str(value)) for value in action.arguments["columns"]
        )
        connection.execute(f"CREATE INDEX {name} ON {table} ({columns})")
        return
    if action.operation_name().startswith("drop_index"):
        connection.execute(
            f"DROP INDEX IF EXISTS {quote_identifier(str(action.arguments['name']))}"
        )
        return
    if action.operation_name().startswith("create_artifact"):
        name = quote_identifier(str(action.arguments["name"]))
        connection.execute(f"CREATE TABLE {name} AS {action.arguments['sql']}")
        return
    if action.operation_name().startswith("drop_artifact"):
        connection.execute(
            f"DROP TABLE IF EXISTS {quote_identifier(str(action.arguments['name']))}"
        )
        return
    if action.operation_name().startswith("ingest"):
        table = quote_identifier(str(action.arguments["table"]))
        source = _quote_literal(str(action.arguments["source"]))
        format_name = str(action.arguments.get("format", "parquet")).lower()
        if format_name == "parquet":
            reader = f"read_parquet({source})"
        elif format_name in {"csv", "tsv"}:
            delimiter = "," if format_name == "csv" else "\\t"
            reader = f"read_csv_auto({source}, delim={_quote_literal(delimiter)})"
        else:
            raise ValueError(f"unsupported ingest format: {format_name}")
        connection.execute(f"CREATE TABLE {table} AS SELECT * FROM {reader}")
        return
    if action.operation_name().startswith("reorganize_layout"):
        table_name = str(action.arguments["table"])
        table = quote_identifier(table_name)
        shadow_name = f"__logicdb_new_{table_name}"
        old_name = f"__logicdb_old_{table_name}"
        shadow = quote_identifier(shadow_name)
        old = quote_identifier(old_name)
        order = ", ".join(
            quote_identifier(str(value)) for value in action.arguments["order_by"]
        )
        connection.execute(
            f"CREATE TABLE {shadow} AS SELECT * FROM {table} ORDER BY {order}"
        )
        connection.execute(f"ALTER TABLE {table} RENAME TO {old_name}")
        connection.execute(f"ALTER TABLE {shadow} RENAME TO {table_name}")
        connection.execute(f"DROP TABLE {old}")
        return
    raise KeyError(f"unsupported evolution action: {action.operation}")


def remove_openops_action(
    connection: duckdb.DuckDBPyConnection,
    action: OpenOpsAction,
) -> None:
    """Remove one independently deletable member from a private target."""

    if action.operation_name().startswith("build_index"):
        connection.execute(
            f"DROP INDEX IF EXISTS {quote_identifier(str(action.arguments['name']))}"
        )
        return
    if action.operation_name().startswith("create_artifact"):
        connection.execute(
            f"DROP TABLE IF EXISTS {quote_identifier(str(action.arguments['name']))}"
        )
        return
    raise ValueError("layout members cannot be deleted from an existing incarnation")


def action_is_deletable(action: OpenOpsAction) -> bool:
    return action.operation_name().startswith(("build_index", "create_artifact"))


def _realization_family(action: OpenOpsAction) -> str:
    if action.operation_name().startswith(("reorganize_layout", "ingest")):
        return "layout"
    if action.operation_name().startswith("create_artifact"):
        return "reusable_computation"
    return "index"


@dataclass
class DuckDBPrivateTarget:
    """One build-once target isolated from concurrent analytical serving."""

    plan: PrivateRealizationPlan
    directory: Path
    database_path: Path
    baseline: duckdb.DuckDBPyConnection
    candidate: duckdb.DuckDBPyConnection
    apply_ms: float = 0.0
    action_apply_ms: dict[str, float] = field(default_factory=dict)
    removed_action_ids: list[str] = field(default_factory=list)

    @classmethod
    def create(
        cls,
        source_path: str | Path,
        actions: Sequence[OpenOpsAction],
    ) -> "DuckDBPrivateTarget":
        if not actions:
            raise ValueError("private realization requires a selected target")
        request = PrivateRealizationRequest.from_families(
            (_realization_family(action) for action in actions),
            # The published database remains visible to foreground workers.
            external_state=True,
        )
        plan = choose_private_realization(
            duckdb_private_realization_capabilities(duckdb.__version__),
            request,
        )
        source = Path(source_path)
        checkpoint = duckdb.connect(str(source))
        try:
            checkpoint.execute("CHECKPOINT")
        finally:
            checkpoint.close()
        directory = Path(tempfile.mkdtemp(prefix="logicdb-evolution-"))
        private_path = directory / "private.duckdb"
        baseline = None
        candidate = None
        try:
            shutil.copy2(source, private_path)
            baseline = duckdb.connect(str(source))
            candidate = duckdb.connect(str(private_path))
            return cls(
                plan=plan,
                directory=directory,
                database_path=private_path,
                baseline=baseline,
                candidate=candidate,
            )
        except Exception:
            if baseline is not None:
                baseline.close()
            if candidate is not None:
                candidate.close()
            shutil.rmtree(directory, ignore_errors=True)
            raise

    def apply(self, actions: Sequence[OpenOpsAction]) -> None:
        for action in actions:
            started = time.perf_counter()
            apply_openops_action(self.candidate, action)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self.action_apply_ms[action.action_id] = elapsed_ms
            self.apply_ms += elapsed_ms

    def remove(self, actions: Sequence[OpenOpsAction]) -> None:
        for action in reversed(tuple(actions)):
            remove_openops_action(self.candidate, action)
            self.removed_action_ids.append(action.action_id)

    def close(self, *, retain_files: bool) -> None:
        try:
            self.baseline.close()
        finally:
            try:
                self.candidate.close()
            finally:
                if not retain_files:
                    shutil.rmtree(self.directory, ignore_errors=True)


def discard_private_target(directory: Path | None) -> None:
    if directory is not None:
        shutil.rmtree(directory, ignore_errors=True)


__all__ = [
    "PrivateRealizationCapabilities",
    "PrivateRealizationPlan",
    "PrivateRealizationRequest",
    "DuckDBPrivateTarget",
    "SELECTIVE_PRIVATE_COPY",
    "TRANSACTIONAL_INCREMENTAL_TARGET",
    "TRANSACTIONAL_TARGET",
    "action_is_deletable",
    "apply_openops_action",
    "choose_private_realization",
    "discard_private_target",
    "duckdb_private_realization_capabilities",
    "remove_openops_action",
]
