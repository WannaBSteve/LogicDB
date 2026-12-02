"""Executable semantics for the co-optimization ablations."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CooptimizationVariant:
    name: str
    sketch_guided: bool
    evolution_enabled: bool
    analytical_evidence_to_evolution: bool
    published_state_to_serving: bool

    @property
    def flags(self) -> tuple[bool, bool, bool, bool]:
        return (
            self.sketch_guided,
            self.evolution_enabled,
            self.analytical_evidence_to_evolution,
            self.published_state_to_serving,
        )


VARIANTS = {
    item.name: item
    for item in (
        CooptimizationVariant("without-both", False, False, False, False),
        CooptimizationVariant("without-evolution", True, False, False, False),
        CooptimizationVariant("without-serving", False, True, False, True),
        CooptimizationVariant("without-coupling", True, True, False, False),
        CooptimizationVariant("without-evolution-to-serving", True, True, True, False),
        CooptimizationVariant("without-serving-to-evolution", True, True, False, True),
        CooptimizationVariant("logicdb", True, True, True, True),
    )
}


def cooptimization_variant(name: str) -> CooptimizationVariant:
    try:
        return VARIANTS[str(name)]
    except KeyError as exc:
        raise ValueError(f"unknown co-optimization variant: {name}") from exc


__all__ = ["CooptimizationVariant", "VARIANTS", "cooptimization_variant"]
