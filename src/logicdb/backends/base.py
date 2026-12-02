"""Backend protocols and structured operation observations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence


@dataclass(frozen=True)
class OperationObservation:
    operation: str
    ok: bool
    elapsed_ms: float
    value: Any = None
    columns: tuple[str, ...] = ()
    objects: tuple[str, ...] = ()
    result_digest: str = ""
    check_results: Mapping[str, Any] = field(default_factory=dict)
    error: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "ok": self.ok,
            "elapsed_ms": self.elapsed_ms,
            "value": self.value,
            "columns": list(self.columns),
            "objects": list(self.objects),
            "result_digest": self.result_digest,
            "check_results": dict(self.check_results),
            "error": self.error,
            "metadata": dict(self.metadata),
        }


class AnalyticalBackend(Protocol):
    name: str

    @property
    def capabilities(self) -> frozenset[str]: ...

    def inspect_schema(self) -> Mapping[str, Any]: ...

    def execute(self, operation: str, arguments: Mapping[str, Any]) -> OperationObservation: ...


def evaluate_checks(
    columns: Sequence[str],
    rows: Sequence[Sequence[Any]],
    checks: Mapping[str, Any],
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for check_id, specification in checks.items():
        if isinstance(specification, str):
            kind, _, value = specification.partition(":")
        elif isinstance(specification, Mapping):
            kind = str(specification.get("kind", ""))
            value = str(specification.get("value", ""))
        else:
            kind = ""
            value = ""
        passed = False
        if kind == "non_empty":
            passed = bool(rows)
        elif kind == "one_row":
            passed = len(rows) == 1
        elif kind == "column":
            passed = value in columns
        elif kind == "row_count":
            try:
                passed = len(rows) == int(value)
            except ValueError:
                passed = False
        elif kind == "unique" and value in columns:
            index = list(columns).index(value)
            values = [row[index] for row in rows]
            passed = len(values) == len(set(values))
        results[str(check_id)] = {
            "passed": passed,
            "evidence": {"kind": kind, "value": value, "row_count": len(rows)},
        }
    return results


def link_schema(
    schema: Mapping[str, Any],
    *,
    question: str = "",
    tables: tuple[str, ...] = (),
    top_k: int = 8,
) -> dict[str, Any]:
    """Return an explicit or lexical question-conditioned schema subset."""

    requested = {str(value).lower() for value in tables if str(value)}
    if requested:
        return {
            name: value
            for name, value in schema.items()
            if name.lower() in requested
        }
    tokens = {
        token
        for token in re.findall(r"[a-z][a-z0-9_]+", str(question).lower())
        if len(token) > 2
    }
    ranked = []
    for name, value in schema.items():
        fields = {name.lower()}
        if isinstance(value, Mapping):
            for column in value.get("columns", ()):
                if isinstance(column, Mapping) and column.get("name"):
                    fields.add(str(column["name"]).lower())
        score = sum(
            2 if token == field else 1
            for token in tokens
            for field in fields
            if token == field or token in field or field in token
        )
        ranked.append((score, name, value))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    selected = [item for item in ranked if item[0] > 0] or ranked
    return {name: value for _, name, value in selected[: max(1, int(top_k))]}

