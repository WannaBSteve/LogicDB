"""Causal workload context built from completed requests."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional


@dataclass(frozen=True)
class WorkloadObservation:
    request_id: str
    operation: str
    arguments: Mapping[str, Any]
    objects: tuple[str, ...]
    elapsed_ms: float
    validated: bool
    result_digest: str = ""
    waypoint_id: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_record(self) -> Dict[str, Any]:
        record = {
            "request_id": self.request_id,
            "operation": self.operation,
            "arguments": dict(self.arguments),
            "objects": list(self.objects),
            "elapsed_ms": self.elapsed_ms,
            "observed_cost_ms": self.elapsed_ms,
            "validated": self.validated,
            "result_digest": self.result_digest,
            "waypoint_id": self.waypoint_id,
        }
        record.update(dict(self.metadata))
        return record


class WorkloadContext:
    """Completed execution traces and the evidence retained from them.

    Every attempted execution unit is kept in request order.  Evidence is the
    validated subset attached to waypoints that remain solved when the request
    finishes.
    """

    def __init__(self, max_observations: Optional[int] = 240) -> None:
        if max_observations is not None and max_observations < 0:
            raise ValueError("max_observations must be nonnegative or None")
        if max_observations == 0:
            max_observations = None
        self.max_observations = max_observations
        self._observations: Deque[WorkloadObservation] = deque(maxlen=max_observations)
        self._evidence_waypoints: Dict[str, Dict[str, Optional[int]]] = {}

    def append(self, observation: WorkloadObservation) -> None:
        evicted_request = None
        if (
            self._observations.maxlen is not None
            and len(self._observations) == self._observations.maxlen
        ):
            evicted_request = self._observations[0].request_id
        self._observations.append(observation)
        if evicted_request and not any(
            item.request_id == evicted_request for item in self._observations
        ):
            self._evidence_waypoints.pop(evicted_request, None)

    def extend(self, observations: Iterable[WorkloadObservation]) -> None:
        for observation in observations:
            self.append(observation)

    def finalize_evidence(
        self,
        request_id: str,
        waypoint_ids: Iterable[str] | Mapping[str, int],
    ) -> None:
        """Replace the retained evidence set for one completed request."""

        if isinstance(waypoint_ids, Mapping):
            retained = {
                str(waypoint_id): int(epoch)
                for waypoint_id, epoch in waypoint_ids.items()
                if str(waypoint_id)
            }
        else:
            retained = {
                str(waypoint_id): None
                for waypoint_id in waypoint_ids
                if str(waypoint_id)
            }
        self._evidence_waypoints[str(request_id)] = retained

    @staticmethod
    def _retained_evidence(
        item: WorkloadObservation,
        retained: Mapping[str, Optional[int]],
    ) -> bool:
        if not item.validated or not item.waypoint_id or item.waypoint_id not in retained:
            return False
        expected_epoch = retained[item.waypoint_id]
        if expected_epoch is None:
            return True
        return int(item.metadata.get("waypoint_epoch", -1)) == expected_epoch

    def trace_records(self) -> List[Dict[str, Any]]:
        """Return the complete chronological execution trace."""

        return [item.to_record() for item in self._observations]

    def evidence_records(self) -> List[Dict[str, Any]]:
        """Return validated units supporting the final solved waypoints."""

        result: List[Dict[str, Any]] = []
        for item in self._observations:
            retained = self._evidence_waypoints.get(item.request_id, {})
            if self._retained_evidence(item, retained):
                record = item.to_record()
                record["analytical_evidence"] = True
                result.append(record)
        return result

    def evolution_records(self, *, include_evidence: bool = True) -> List[Dict[str, Any]]:
        """Return trace records annotated with their evidence role."""

        result = []
        for item in self._observations:
            row = item.to_record()
            retained = self._evidence_waypoints.get(item.request_id, {})
            row["analytical_evidence"] = bool(
                include_evidence
                and self._retained_evidence(item, retained)
            )
            result.append(row)
        return result

    def records(self, *, validated_only: bool = True) -> List[Dict[str, Any]]:
        """Compatibility view for consumers that require validated units."""

        return [
            item.to_record()
            for item in self._observations
            if item.validated or not validated_only
        ]

    def __len__(self) -> int:
        return len(self._observations)
