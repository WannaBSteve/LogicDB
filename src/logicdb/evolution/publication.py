"""Transactional publication of a privately measured target configuration."""

from __future__ import annotations

import time
from typing import Any, Sequence, Tuple

from logicdb.openops import OpenOpsAction, PublishedObject

from .realization import apply_openops_action


def versions_current(
    *,
    state_version: int,
    schema_version: int,
    base_state_version: int,
    base_schema_version: int,
) -> bool:
    """Return whether the measured target still matches the published state."""

    return (
        int(state_version) == int(base_state_version)
        and int(schema_version) == int(base_schema_version)
    )


def publish_actions_atomically(
    connection: Any,
    actions: Sequence[OpenOpsAction],
) -> float:
    """Apply one refined target at a transactional publication safe point."""

    started = time.perf_counter()
    connection.execute("BEGIN TRANSACTION")
    try:
        for action in actions:
            apply_openops_action(connection, action)
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    return (time.perf_counter() - started) * 1000.0


def describe_published_actions(
    actions: Sequence[OpenOpsAction],
) -> Tuple[PublishedObject, ...]:
    """Convert committed actions into the database context exposed to serving."""

    return tuple(
        PublishedObject(
            object_id=action.action_id,
            family=action.family.value,
            name=str(
                action.arguments.get("name")
                or action.arguments.get("table")
                or action.target
            ),
            definition={
                "operation": action.operation_name(),
                "arguments": dict(action.arguments),
                "scope": {
                    role: list(values)
                    for role, values in action.effective_scope().items()
                },
            },
            source_objects=tuple(
                str(value)
                for value in (
                    action.arguments.get("source_tables")
                    or (
                        [action.arguments["table"]]
                        if action.arguments.get("table")
                        else []
                    )
                )
            ),
        )
        for action in actions
        if not action.operation_name().startswith("drop_")
    )


__all__ = [
    "describe_published_actions",
    "publish_actions_atomically",
    "versions_current",
]
