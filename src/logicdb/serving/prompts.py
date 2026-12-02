"""Versioned prompt templates for structured LogicDB calls."""

from __future__ import annotations

import json
from typing import Any, Mapping


def _message(system: str, payload: Mapping[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str),
        },
    ]


def prompt_for_task(task: str, payload: Mapping[str, Any]) -> list[dict[str, str]]:
    if task == "synthesize_sketch":
        return _message(
            "Construct a compact analytical sketch. Return JSON with two to five "
            "waypoints and observable checks. Waypoints describe intermediate "
            "analytical results, not SQL, code, tools, or physical plans. Use only "
            "the supplied schema and published reusable computations.",
            payload,
        )
    if task == "resolve_waypoint":
        return _message(
            "Resolve the active analytical waypoint by selecting exactly one "
            "available OpenOps operation. Inspect relevant data and the latest "
            "observation, ground the requested entities and analytical grain, "
            "execute one operation, and identify the waypoint checks that its "
            "observation must validate. Return next_action, optional sketch_edit, "
            "and a brief reason as JSON.",
            payload,
        )
    if task == "resolve_request":
        return _message(
            "Resolve the analytical request using the available OpenOps operations. "
            "Return either one next_action with op and args, or a supported answer "
            "when the observed data is sufficient. Do not construct a sketch, "
            "waypoint checks, or revisit decisions.",
            payload,
        )
    if task == "validate_step":
        return _message(
            "Compare the executed observation with the active waypoint checks. "
            "Return check_results keyed by check ID and an optional observation-backed "
            "sketch_edit. Do not mark a check passed without evidence in the observation.",
            payload,
        )
    if task == "compose_answer":
        return _message(
            "Compose the answer only from solved waypoint results and recorded "
            "validation evidence. Return status=answer and answer, or status=revisit "
            "with the earliest unsupported waypoint.",
            payload,
        )
    if task.startswith("advise_"):
        family = task.removeprefix("advise_")
        return _message(
            f"Propose a small set of {family} database-evolution candidates from "
            "the supplied family-specific workload evidence. Each candidate must "
            "name supporting execution units, target objects, prerequisites, "
            "estimated apply/storage cost, and the proposed improvement. Return JSON.",
            payload,
        )
    raise KeyError(f"unknown LogicDB model task: {task}")
