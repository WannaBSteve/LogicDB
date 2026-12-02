"""Database context visible to serving and evolution."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple

from logicdb.openops.state import CoOptimizationState


@dataclass
class DatabaseContext:
    backend: str
    schema: Mapping[str, Any]
    statistics: Mapping[str, Any] = field(default_factory=dict)
    capabilities: frozenset[str] = frozenset()
    state: CoOptimizationState = field(default_factory=CoOptimizationState)

    def public_objects(self) -> Dict[str, Any]:
        return {
            object_id: {
                "family": item.family,
                "name": item.name,
                "definition": dict(item.definition),
                "source_objects": list(item.source_objects),
                "version": item.published_version,
            }
            for object_id, item in sorted(self.state.published_objects.items())
        }

    @staticmethod
    def _normalized_sql(sql: str) -> str:
        return re.sub(r"\s+", " ", str(sql).strip().rstrip(";")).casefold()

    def route_sql(self, sql: str) -> Tuple[str, Optional[str]]:
        """Resolve an exact validated computation to its published artifact."""

        normalized = self._normalized_sql(sql)
        for object_id, item in sorted(self.state.published_objects.items()):
            if item.family != "reusable_computation":
                continue
            arguments = item.definition.get("arguments", {})
            if not isinstance(arguments, Mapping):
                continue
            source_sql = str(arguments.get("sql") or "")
            if not source_sql or self._normalized_sql(source_sql) != normalized:
                continue
            name = str(item.name)
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                continue
            return f'SELECT * FROM "{name}"', object_id
        return str(sql), None

