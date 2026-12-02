"""Network-free structured model for tests and examples."""

from __future__ import annotations

from collections import defaultdict, deque
from copy import deepcopy
from typing import Any, Deque, Dict, Iterable, Mapping


class DeterministicModel:
    """Structured model backed by explicit response queues."""

    def __init__(self, responses: Mapping[str, Iterable[Mapping[str, Any]]]) -> None:
        self._responses: Dict[str, Deque[Mapping[str, Any]]] = defaultdict(deque)
        for task, rows in responses.items():
            self._responses[task].extend(deepcopy(list(rows)))
        self.calls: list[tuple[str, Mapping[str, Any]]] = []

    def generate(self, task: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        self.calls.append((task, deepcopy(dict(payload))))
        if not self._responses[task]:
            raise RuntimeError(f"no deterministic response remains for task {task!r}")
        return deepcopy(dict(self._responses[task].popleft()))
