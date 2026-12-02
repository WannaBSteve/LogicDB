"""Versioned state exchanged by serving and evolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping


@dataclass(frozen=True)
class PublishedObject:
    object_id: str
    family: str
    name: str
    definition: Mapping[str, Any]
    source_objects: tuple[str, ...] = ()
    published_version: int = 0


@dataclass
class CoOptimizationState:
    """Persistent state shared across requests and evolution rounds."""

    version: int = 0
    schema_version: int = 0
    workload_context: List[Dict[str, Any]] = field(default_factory=list)
    database_context: Dict[str, Any] = field(default_factory=dict)
    published_objects: Dict[str, PublishedObject] = field(default_factory=dict)
    evolution_history: List[Dict[str, Any]] = field(default_factory=list)

    def publish(
        self,
        objects: List[PublishedObject],
        measurement: Mapping[str, Any],
        *,
        removed_names: Iterable[str] = (),
    ) -> None:
        self.version += 1
        self.schema_version += 1
        removed = {str(value) for value in removed_names}
        for object_id, item in tuple(self.published_objects.items()):
            if object_id in removed or item.name in removed:
                del self.published_objects[object_id]
        for item in objects:
            self.published_objects[item.object_id] = PublishedObject(
                object_id=item.object_id,
                family=item.family,
                name=item.name,
                definition=dict(item.definition),
                source_objects=tuple(item.source_objects),
                published_version=self.version,
            )
        self.evolution_history.append(
            {
                "version": self.version,
                "published": [item.object_id for item in objects],
                "removed": sorted(removed),
                "measurement": dict(measurement),
                "published_at": datetime.now(timezone.utc).isoformat(),
            }
        )
