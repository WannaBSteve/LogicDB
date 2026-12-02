"""Structured model boundary used by LogicDB policies and advisors."""

from __future__ import annotations

from typing import Any, Mapping, Protocol


class StructuredModel(Protocol):
    def generate(self, task: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return one JSON-compatible object for a named LogicDB task."""

