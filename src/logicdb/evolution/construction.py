"""Measured construction-cost estimates for evolution candidates."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Mapping

from logicdb.openops import OpenOpsAction


def _finite_nonnegative(value: object, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float(default)
    return parsed if math.isfinite(parsed) and parsed >= 0.0 else float(default)


def action_fingerprint(action: OpenOpsAction) -> str:
    payload = {
        "family": action.family.value,
        "operation": action.operation_name(),
        "target": action.target,
        "arguments": action.arguments,
    }
    encoded = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass
class ConstructionCostModel:
    """Prefer matching measurements, then calibrated family throughput."""

    prior_throughput_mb_s: Mapping[str, float] = field(
        default_factory=lambda: {
            "schema_layout": 450.0,
            "index": 250.0,
            "reusable_computation": 700.0,
        }
    )
    fixed_ms: float = 0.2
    history_limit: int = 32
    _exact_ms: Dict[str, Deque[float]] = field(default_factory=lambda: defaultdict(deque))
    _throughput_mb_s: Dict[str, Deque[float]] = field(
        default_factory=lambda: defaultdict(deque)
    )

    def estimate(self, action: OpenOpsAction) -> tuple[float, str]:
        exact = self._exact_ms.get(action_fingerprint(action))
        if exact:
            return float(statistics.median(exact)), "matching_measurement"
        family = action.family.value
        measured = self._throughput_mb_s.get(family)
        throughput = (
            float(statistics.median(measured))
            if measured
            else _finite_nonnegative(self.prior_throughput_mb_s.get(family), 1.0)
        )
        size_mb = max(
            _finite_nonnegative(action.estimated_storage_mb),
            _finite_nonnegative(action.metadata.get("construction_input_mb")),
        )
        return self.fixed_ms + 1000.0 * size_mb / max(1e-9, throughput), (
            "measured_family_throughput" if measured else "family_throughput_prior"
        )

    def observe(
        self,
        action: OpenOpsAction,
        elapsed_ms: float,
        *,
        size_mb: float | None = None,
    ) -> None:
        elapsed = _finite_nonnegative(elapsed_ms)
        if elapsed <= 0.0:
            return
        exact = self._exact_ms[action_fingerprint(action)]
        exact.append(elapsed)
        while len(exact) > self.history_limit:
            exact.popleft()
        size = _finite_nonnegative(
            size_mb if size_mb is not None else action.estimated_storage_mb
        )
        variable_ms = max(0.0, elapsed - self.fixed_ms)
        if size > 0.0 and variable_ms > 0.0:
            samples = self._throughput_mb_s[action.family.value]
            samples.append(1000.0 * size / variable_ms)
            while len(samples) > self.history_limit:
                samples.popleft()

    def annotate(self, action: OpenOpsAction) -> None:
        estimate_ms, source = self.estimate(action)
        action.estimated_apply_ms = estimate_ms
        action.metadata["construction_cost_source"] = source


__all__ = ["ConstructionCostModel", "action_fingerprint"]
