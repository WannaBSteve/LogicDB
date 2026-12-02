"""Sketch-guided analytical serving over registered OpenOps operations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from logicdb.backends.base import AnalyticalBackend
from logicdb.context import (
    DatabaseContext,
    WorkloadContext,
    WorkloadObservation,
    request_projection,
)
from logicdb.llm.base import StructuredModel
from logicdb.openops import OpenOpsRegistry, OperationMode, default_registry

from .sketch import AnalyticalSketch, WaypointStatus, fallback_sketch, parse_synthesis_response


@dataclass(frozen=True)
class ServingTraceStep:
    waypoint_id: str
    operation: str
    arguments: Mapping[str, Any]
    observation: Mapping[str, Any]
    validation: Mapping[str, Any]
    transition: Mapping[str, Any]


@dataclass(frozen=True)
class ServingResult:
    request_id: str
    answer: Any
    status: str
    sketch: Mapping[str, Any]
    trace: tuple[ServingTraceStep, ...]
    model_calls: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "answer": self.answer,
            "status": self.status,
            "sketch": dict(self.sketch),
            "trace": [step.__dict__ for step in self.trace],
            "model_calls": self.model_calls,
        }


class ServingService:
    def __init__(
        self,
        backend: AnalyticalBackend,
        model: StructuredModel,
        database_context: DatabaseContext,
        workload_context: WorkloadContext,
        *,
        registry: Optional[OpenOpsRegistry] = None,
        max_steps: int = 10,
        native_workload_context: Optional[WorkloadContext] = None,
    ) -> None:
        self.backend = backend
        self.model = model
        self.database_context = database_context
        self.workload_context = workload_context
        self.registry = registry or default_registry()
        self.max_steps = max_steps
        self.native_workload_context = native_workload_context

    @staticmethod
    def _native_observation(
        *,
        request_id: str,
        operation: str,
        arguments: Mapping[str, Any],
        observation: Any,
    ) -> WorkloadObservation:
        return WorkloadObservation(
            request_id=request_id,
            operation=operation,
            arguments=dict(arguments),
            objects=observation.objects,
            elapsed_ms=observation.elapsed_ms,
            validated=bool(observation.ok),
            result_digest=observation.result_digest,
            metadata={
                "sql": arguments.get("sql", observation.metadata.get("sql", "")),
                "completion_status": "ok" if observation.ok else "failed",
            },
        )

    def _synthesize(self, question: str) -> AnalyticalSketch:
        payload = {
            "question": question,
            "database_context": request_projection(self.database_context),
        }
        try:
            raw = self.model.generate("synthesize_sketch", payload)
            return parse_synthesis_response(question, json.dumps(raw))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            return fallback_sketch(question)

    @staticmethod
    def _reactivate(sketch: AnalyticalSketch, waypoint_id: str) -> None:
        sketch.revisit_from(waypoint_id)

    def serve(self, question: str, *, request_id: str) -> ServingResult:
        sketch = self._synthesize(question)
        surface = self.registry.project(OperationMode.SERVE, self.backend.capabilities)
        trace: list[ServingTraceStep] = []
        model_calls = 1

        for _ in range(self.max_steps):
            if sketch.complete():
                composition = self.model.generate(
                    "compose_answer",
                    {
                        "question": question,
                        "sketch": sketch.to_dict(),
                        "trace": [step.__dict__ for step in trace],
                    },
                )
                model_calls += 1
                if composition.get("status") == "revisit":
                    waypoint_id = str(composition.get("revisit_waypoint") or "")
                    if waypoint_id:
                        self._reactivate(sketch, waypoint_id)
                        continue
                self.workload_context.finalize_evidence(
                    request_id,
                    {
                        waypoint.waypoint_id: sketch.waypoint_epoch(
                            waypoint.waypoint_id
                        )
                        for waypoint in sketch.waypoints
                        if waypoint.status == WaypointStatus.SOLVED
                    },
                )
                return ServingResult(
                    request_id=request_id,
                    answer=composition.get("answer"),
                    status="answered",
                    sketch=sketch.to_dict(),
                    trace=tuple(trace),
                    model_calls=model_calls,
                )

            active = sketch.active_waypoint() or sketch.activate_next()
            if active is None:
                break
            local_context = sketch.local_context(
                recent_observation=trace[-1].observation if trace else None,
                data_context=[json.dumps(request_projection(self.database_context), default=str)],
                published_relations=list(self.database_context.public_objects()),
                available_actions=surface.model_schema(),
            )
            proposal = self.model.generate(
                "resolve_waypoint",
                {
                    "question": question,
                    "local_context": local_context,
                    "available_actions": surface.model_schema(),
                },
            )
            model_calls += 1
            next_action = proposal.get("next_action")
            if not isinstance(next_action, Mapping):
                raise ValueError("resolve_waypoint must return next_action")
            operation = str(next_action.get("op") or "")
            if operation not in surface.contracts:
                raise ValueError(f"operation {operation!r} is not available")
            arguments = next_action.get("args")
            if not isinstance(arguments, Mapping):
                raise ValueError("next_action.args must be an object")
            argument_errors = surface.contracts[operation].validate_arguments(
                arguments, surface.capabilities
            )
            if argument_errors:
                raise ValueError(
                    f"invalid arguments for {operation!r}: {', '.join(argument_errors)}"
                )

            observation = self.backend.execute(operation, arguments)
            validation: Mapping[str, Any]
            if observation.check_results:
                validation = {"check_results": observation.check_results}
            else:
                validation = self.model.generate(
                    "validate_step",
                    {
                        "question": question,
                        "active_waypoint": active.to_dict(),
                        "checks": [item.to_dict() for item in sketch.checks_for(active.waypoint_id)],
                        "operation": operation,
                        "arguments": dict(arguments),
                        "observation": observation.to_dict(),
                    },
                )
                model_calls += 1
            checked_observation = observation.to_dict()
            checked_observation["check_results"] = dict(validation.get("check_results") or {})
            checked_observation["ok"] = bool(observation.ok)
            sketch_edit = validation.get("sketch_edit") or proposal.get("sketch_edit")
            transition = sketch.apply_observation(
                action_name=operation,
                observation=checked_observation,
                edit_proposal=sketch_edit if isinstance(sketch_edit, Mapping) else None,
            )
            trace.append(
                ServingTraceStep(
                    waypoint_id=active.waypoint_id,
                    operation=operation,
                    arguments=dict(arguments),
                    observation=observation.to_dict(),
                    validation=dict(validation),
                    transition=transition.to_dict(),
                )
            )
            metadata: Dict[str, Any] = {
                "check_results": checked_observation["check_results"],
                "sql": arguments.get("sql", observation.metadata.get("sql", "")),
                "waypoint_epoch": sketch.waypoint_epoch(active.waypoint_id),
            }
            self.workload_context.append(
                WorkloadObservation(
                    request_id=request_id,
                    operation=operation,
                    arguments=dict(arguments),
                    objects=observation.objects,
                    elapsed_ms=observation.elapsed_ms,
                    validated=bool(observation.ok and not transition.failed_checks),
                    result_digest=observation.result_digest,
                    waypoint_id=active.waypoint_id,
                    metadata=metadata,
                )
            )
            if (
                self.native_workload_context is not None
                and self.native_workload_context is not self.workload_context
            ):
                self.native_workload_context.append(
                    self._native_observation(
                        request_id=request_id,
                        operation=operation,
                        arguments=arguments,
                        observation=observation,
                    )
                )

        return ServingResult(
            request_id=request_id,
            answer=None,
            status="budget_exhausted",
            sketch=sketch.to_dict(),
            trace=tuple(trace),
            model_calls=model_calls,
        )


class BaseServingService:
    """Request-level resolver without sketch guidance."""

    def __init__(
        self,
        backend: AnalyticalBackend,
        model: StructuredModel,
        database_context: DatabaseContext,
        workload_context: WorkloadContext,
        *,
        registry: Optional[OpenOpsRegistry] = None,
        max_steps: int = 10,
    ) -> None:
        self.backend = backend
        self.model = model
        self.database_context = database_context
        self.workload_context = workload_context
        self.registry = registry or default_registry()
        self.max_steps = max_steps

    def serve(self, question: str, *, request_id: str) -> ServingResult:
        surface = self.registry.project(OperationMode.SERVE, self.backend.capabilities)
        trace: list[ServingTraceStep] = []
        recent_observation: Mapping[str, Any] | None = None
        for model_calls in range(1, self.max_steps + 1):
            proposal = self.model.generate(
                "resolve_request",
                {
                    "question": question,
                    "database_context": request_projection(self.database_context),
                    "recent_observation": recent_observation,
                    "available_actions": surface.model_schema(),
                },
            )
            if "answer" in proposal and not proposal.get("next_action"):
                return ServingResult(
                    request_id=request_id,
                    answer=proposal.get("answer"),
                    status="answered",
                    sketch={},
                    trace=tuple(trace),
                    model_calls=model_calls,
                )
            next_action = proposal.get("next_action")
            if not isinstance(next_action, Mapping):
                raise ValueError("resolve_request must return next_action or answer")
            operation = str(next_action.get("op") or "")
            if operation not in surface.contracts:
                raise ValueError(f"operation {operation!r} is not available")
            arguments = next_action.get("args")
            if not isinstance(arguments, Mapping):
                raise ValueError("next_action.args must be an object")
            argument_errors = surface.contracts[operation].validate_arguments(
                arguments, surface.capabilities
            )
            if argument_errors:
                raise ValueError(
                    f"invalid arguments for {operation!r}: {', '.join(argument_errors)}"
                )
            observation = self.backend.execute(operation, arguments)
            recent_observation = observation.to_dict()
            trace.append(
                ServingTraceStep(
                    waypoint_id="",
                    operation=operation,
                    arguments=dict(arguments),
                    observation=recent_observation,
                    validation={},
                    transition={"status": "executed"},
                )
            )
            self.workload_context.append(
                ServingService._native_observation(
                    request_id=request_id,
                    operation=operation,
                    arguments=arguments,
                    observation=observation,
                )
            )
        return ServingResult(
            request_id=request_id,
            answer=None,
            status="budget_exhausted",
            sketch={},
            trace=tuple(trace),
            model_calls=self.max_steps,
        )
