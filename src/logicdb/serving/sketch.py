"""Lightweight request-local analytical sketches for LogicDB serving.

The sketch organizes an analytical request without replacing the DBMS query
optimizer.  The LLM proposes waypoints and local edits; the runtime owns
status transitions and accepts progress only from executed observations.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence


class WaypointStatus(str, Enum):
    OPEN = "open"
    ACTIVE = "active"
    SOLVED = "solved"
    REVISIT = "revisit"


class CheckStatus(str, Enum):
    OPEN = "open"
    PASSED = "passed"
    FAILED = "failed"


class CyclePhase(str, Enum):
    INSPECT = "inspect"
    GROUND = "ground"
    EXECUTE = "execute"
    VALIDATE = "validate"


@dataclass
class SketchCheck:
    check_id: str
    waypoint_id: str
    condition: str
    status: CheckStatus = CheckStatus.OPEN
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "check_id": self.check_id,
            "waypoint_id": self.waypoint_id,
            "condition": self.condition,
            "status": self.status.value,
            "evidence": dict(self.evidence),
        }


@dataclass
class AnalyticalWaypoint:
    waypoint_id: str
    target: str
    done_when: str
    status: WaypointStatus = WaypointStatus.OPEN
    depends_on: List[str] = field(default_factory=list)
    repair_for: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "waypoint_id": self.waypoint_id,
            "target": self.target,
            "done_when": self.done_when,
            "status": self.status.value,
            "depends_on": list(self.depends_on),
            "repair_for": self.repair_for,
        }


@dataclass
class SketchTransition:
    step: int
    waypoint_id: str
    action_name: str
    phases: List[str]
    observation_ok: bool
    passed_checks: List[str] = field(default_factory=list)
    failed_checks: List[str] = field(default_factory=list)
    edit_applied: Optional[str] = None
    next_waypoint_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "waypoint_id": self.waypoint_id,
            "action_name": self.action_name,
            "phases": list(self.phases),
            "observation_ok": self.observation_ok,
            "passed_checks": list(self.passed_checks),
            "failed_checks": list(self.failed_checks),
            "edit_applied": self.edit_applied,
            "next_waypoint_id": self.next_waypoint_id,
        }


@dataclass
class AnalyticalSketch:
    question: str
    waypoints: List[AnalyticalWaypoint]
    checks: List[SketchCheck] = field(default_factory=list)
    state_version: int = 0
    transitions: List[SketchTransition] = field(default_factory=list)
    failed_routes: List[Dict[str, Any]] = field(default_factory=list)
    waypoint_epochs: Dict[str, int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not self.waypoints:
            raise ValueError("an analytical sketch requires at least one waypoint")
        self._validate_structure()
        self.waypoint_epochs = {
            waypoint.waypoint_id: int(self.waypoint_epochs.get(waypoint.waypoint_id, 0))
            for waypoint in self.waypoints
        }
        if not any(w.status == WaypointStatus.ACTIVE for w in self.waypoints):
            self.activate_next()

    def _validate_structure(self) -> None:
        ids = [w.waypoint_id for w in self.waypoints]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate waypoint id")
        known = set(ids)
        for waypoint in self.waypoints:
            missing = set(waypoint.depends_on) - known
            if missing:
                raise ValueError(f"unknown waypoint dependencies: {sorted(missing)}")
        check_ids = [c.check_id for c in self.checks]
        if len(check_ids) != len(set(check_ids)):
            raise ValueError("duplicate check id")
        for check in self.checks:
            if check.waypoint_id not in known:
                raise ValueError(f"check {check.check_id} targets unknown waypoint")

    def waypoint(self, waypoint_id: str) -> AnalyticalWaypoint:
        for waypoint in self.waypoints:
            if waypoint.waypoint_id == waypoint_id:
                return waypoint
        raise KeyError(waypoint_id)

    def active_waypoint(self) -> Optional[AnalyticalWaypoint]:
        for waypoint in self.waypoints:
            if waypoint.status == WaypointStatus.ACTIVE:
                return waypoint
        return None

    def checks_for(self, waypoint_id: str) -> List[SketchCheck]:
        return [c for c in self.checks if c.waypoint_id == waypoint_id]

    def activate_next(self) -> Optional[AnalyticalWaypoint]:
        for waypoint in self.waypoints:
            if waypoint.status not in {WaypointStatus.OPEN, WaypointStatus.REVISIT}:
                continue
            dependencies = [self.waypoint(dep).status for dep in waypoint.depends_on]
            if all(status == WaypointStatus.SOLVED for status in dependencies):
                waypoint.status = WaypointStatus.ACTIVE
                return waypoint
        return None

    def complete(self) -> bool:
        return all(w.status == WaypointStatus.SOLVED for w in self.waypoints)

    def waypoint_epoch(self, waypoint_id: str) -> int:
        return int(self.waypoint_epochs.get(waypoint_id, 0))

    def revisit_from(self, waypoint_id: str) -> tuple[str, ...]:
        """Reopen one waypoint and every transitive dependent."""

        target = self.waypoint(waypoint_id)
        affected = {target.waypoint_id}
        changed = True
        while changed:
            changed = False
            for waypoint in self.waypoints:
                if waypoint.waypoint_id in affected:
                    continue
                if affected.intersection(waypoint.depends_on):
                    affected.add(waypoint.waypoint_id)
                    changed = True
        for waypoint in self.waypoints:
            if waypoint.status == WaypointStatus.ACTIVE:
                waypoint.status = WaypointStatus.OPEN
            if waypoint.waypoint_id in affected:
                waypoint.status = (
                    WaypointStatus.ACTIVE
                    if waypoint.waypoint_id == target.waypoint_id
                    else WaypointStatus.OPEN
                )
                self.waypoint_epochs[waypoint.waypoint_id] = (
                    self.waypoint_epoch(waypoint.waypoint_id) + 1
                )
        for check in self.checks:
            if check.waypoint_id in affected:
                check.status = CheckStatus.OPEN
                check.evidence = {}
        return tuple(
            waypoint.waypoint_id
            for waypoint in self.waypoints
            if waypoint.waypoint_id in affected
        )

    def compact_header(self) -> str:
        rows = []
        for waypoint in self.waypoints:
            rows.append(
                f"{waypoint.waypoint_id} [{waypoint.status.value}]: "
                f"{waypoint.target} | done when {waypoint.done_when}"
            )
        return "\n".join(rows)

    def local_context(
        self,
        *,
        recent_observation: Optional[Any] = None,
        data_context: Optional[Sequence[str]] = None,
        published_relations: Optional[Sequence[str]] = None,
        available_actions: Optional[Sequence[Any]] = None,
    ) -> Dict[str, Any]:
        active = self.active_waypoint()
        if active is None:
            return {"question": self.question, "sketch_complete": self.complete()}
        return {
            "question": self.question,
            "sketch_header": self.compact_header(),
            "active_waypoint": active.to_dict(),
            "checks": [c.to_dict() for c in self.checks_for(active.waypoint_id)],
            "recent_observation": recent_observation,
            "relevant_data": list(data_context or []),
            "compatible_relations": list(published_relations or []),
            "available_openops": list(available_actions or []),
        }

    def apply_observation(
        self,
        *,
        action_name: str,
        observation: Dict[str, Any],
        edit_proposal: Optional[Dict[str, Any]] = None,
    ) -> SketchTransition:
        """Validate one executed action and commit observation-backed progress."""
        active = self.active_waypoint()
        if active is None:
            raise ValueError("no active waypoint")
        results = observation.get("check_results") or {}
        if not isinstance(results, dict):
            results = {}
        passed: List[str] = []
        failed: List[str] = []
        for check in self.checks_for(active.waypoint_id):
            raw = results.get(check.check_id)
            if isinstance(raw, dict):
                ok = raw.get("passed")
                evidence = raw.get("evidence") or raw
            else:
                ok = raw
                evidence = {"value": raw}
            if ok is True:
                check.status = CheckStatus.PASSED
                check.evidence = dict(evidence) if isinstance(evidence, dict) else {"value": evidence}
                passed.append(check.check_id)
            elif ok is False:
                check.status = CheckStatus.FAILED
                check.evidence = dict(evidence) if isinstance(evidence, dict) else {"value": evidence}
                failed.append(check.check_id)

        edit_name = self._apply_edit(edit_proposal, active, failed)
        required = self.checks_for(active.waypoint_id)
        observation_ok = bool(observation.get("ok", False))
        if observation_ok and not failed and all(c.status == CheckStatus.PASSED for c in required):
            active.status = WaypointStatus.SOLVED
            next_waypoint = self.activate_next()
        else:
            if active.status != WaypointStatus.REVISIT:
                active.status = WaypointStatus.ACTIVE
            next_waypoint = active

        transition = SketchTransition(
            step=len(self.transitions),
            waypoint_id=active.waypoint_id,
            action_name=action_name,
            phases=[phase.value for phase in CyclePhase],
            observation_ok=observation_ok,
            passed_checks=passed,
            failed_checks=failed,
            edit_applied=edit_name,
            next_waypoint_id=next_waypoint.waypoint_id if next_waypoint else None,
        )
        self.transitions.append(transition)
        self.state_version += 1
        return transition

    def _apply_edit(
        self,
        proposal: Optional[Dict[str, Any]],
        active: AnalyticalWaypoint,
        failed_checks: Sequence[str],
    ) -> Optional[str]:
        if not proposal:
            return None
        kind = str(proposal.get("kind") or "").strip().lower()
        if kind == "failed_route":
            self.failed_routes.append(
                {
                    "waypoint_id": active.waypoint_id,
                    "route": str(proposal.get("route") or ""),
                    "reason": str(proposal.get("reason") or ""),
                }
            )
            return kind
        if kind == "add_check":
            condition = str(proposal.get("condition") or "").strip()
            if not condition:
                return None
            check_id = str(proposal.get("check_id") or f"C{len(self.checks) + 1}")
            if any(c.check_id == check_id for c in self.checks):
                return None
            self.checks.append(SketchCheck(check_id, active.waypoint_id, condition))
            return kind
        if kind == "repair_waypoint":
            target = str(proposal.get("target") or "").strip()
            done_when = str(proposal.get("done_when") or "").strip()
            if not target or not done_when:
                return None
            waypoint_id = str(proposal.get("waypoint_id") or f"R{len(self.waypoints) + 1}")
            if any(w.waypoint_id == waypoint_id for w in self.waypoints):
                return None
            repair = AnalyticalWaypoint(
                waypoint_id=waypoint_id,
                target=target,
                done_when=done_when,
                status=WaypointStatus.ACTIVE,
                depends_on=list(active.depends_on),
                repair_for=active.waypoint_id,
            )
            self.waypoint_epochs[waypoint_id] = 0
            self.waypoint_epochs[active.waypoint_id] = (
                self.waypoint_epoch(active.waypoint_id) + 1
            )
            active.status = WaypointStatus.REVISIT
            pos = self.waypoints.index(active)
            self.waypoints.insert(pos, repair)
            return kind
        if kind == "revisit":
            target_id = str(proposal.get("waypoint_id") or active.waypoint_id)
            self.revisit_from(target_id)
            return kind
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "state_version": self.state_version,
            "waypoints": [w.to_dict() for w in self.waypoints],
            "checks": [c.to_dict() for c in self.checks],
            "failed_routes": list(self.failed_routes),
            "transitions": [t.to_dict() for t in self.transitions],
            "complete": self.complete(),
        }


def synthesis_prompt(
    *,
    question: str,
    schema_summary: str,
    affordance_summary: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Build messages for the one-time, request-local sketch synthesis call."""
    system = (
        "Construct a compact analytical sketch for a data-analysis request. "
        "Return JSON only. Waypoints state intermediate analytical results, not SQL, "
        "Python, tools, or physical plans. Checks state observable conditions needed "
        "to trust a waypoint. Use two to five waypoints and only necessary checks."
    )
    user = (
        f"Question:\n{question}\n\nSchema summary:\n{schema_summary}\n\n"
        f"Visible affordances:\n{affordance_summary or 'base data routes only'}\n\n"
        "Return: {\"waypoints\":[{\"id\":\"W1\",\"target\":\"...\","
        "\"done_when\":\"...\",\"depends_on\":[]}],"
        "\"checks\":[{\"id\":\"C1\",\"waypoint_id\":\"W1\","
        "\"condition\":\"...\"}]}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def step_prompt(sketch: AnalyticalSketch, local_context: Dict[str, Any]) -> str:
    """Render the waypoint-local cycle instruction injected before an LLM step."""
    return (
        "[Analytical sketch]\n"
        + json.dumps(local_context, ensure_ascii=False, separators=(",", ":"))
        + "\nResolve the active waypoint through one local cycle: "
        "Inspect the relevant data and latest observation; Ground the intent to "
        "visible tables, columns, joins, and reusable computations; Execute one "
        "available operation; Validate its observation against the attached "
        "checks. Propose a local sketch edit only when execution exposes a missing "
        "check, a repair waypoint, a failed route, or a necessary revisit."
    )


def parse_synthesis_response(question: str, content: str) -> AnalyticalSketch:
    """Parse a bounded JSON sketch and enforce analytical waypoint structure."""
    text = str(content or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    payload = json.loads(text)
    raw_waypoints = list(payload.get("waypoints") or [])[:5]
    if not raw_waypoints:
        raise ValueError("sketch response has no waypoints")
    forbidden = re.compile(r"\b(select|with|create\s+index|import\s+pandas|read_table\s*\()\b", re.I)
    waypoints: List[AnalyticalWaypoint] = []
    for i, raw in enumerate(raw_waypoints, start=1):
        target = str(raw.get("target") or "").strip()
        done_when = str(raw.get("done_when") or "").strip()
        if not target or not done_when or forbidden.search(target + " " + done_when):
            raise ValueError("waypoints must describe analytical results, not executable steps")
        waypoints.append(
            AnalyticalWaypoint(
                waypoint_id=str(raw.get("id") or f"W{i}"),
                target=target,
                done_when=done_when,
                depends_on=[str(x) for x in list(raw.get("depends_on") or [])],
            )
        )
    known = {w.waypoint_id for w in waypoints}
    checks: List[SketchCheck] = []
    for i, raw in enumerate(list(payload.get("checks") or [])[:10], start=1):
        waypoint_id = str(raw.get("waypoint_id") or "")
        condition = str(raw.get("condition") or "").strip()
        if waypoint_id not in known or not condition or forbidden.search(condition):
            continue
        checks.append(SketchCheck(str(raw.get("id") or f"C{i}"), waypoint_id, condition))
    return AnalyticalSketch(question=question, waypoints=waypoints, checks=checks)


def fallback_sketch(question: str) -> AnalyticalSketch:
    """Minimal analytical sketch used when synthesis cannot be parsed."""
    return AnalyticalSketch(
        question=question,
        waypoints=[
            AnalyticalWaypoint(
                waypoint_id="W1",
                target="Ground the requested entities, measures, and comparison scope",
                done_when="the relevant data scope and analytical grain are explicit",
            ),
            AnalyticalWaypoint(
                waypoint_id="W2",
                target="Compute and return the requested analytical result",
                done_when="the executed result matches the requested shape and semantics",
                depends_on=["W1"],
            ),
        ],
        checks=[
            SketchCheck("C1", "W1", "referenced tables and columns exist"),
            SketchCheck("C2", "W2", "result shape matches the question"),
        ],
    )
