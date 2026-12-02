"""Coupled serving-and-evolution runtime."""

from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
from typing import Iterable, Optional

from logicdb.backends import DuckDBBackend
from logicdb.context import DatabaseContext, WorkloadContext
from logicdb.evolution import CandidateAdvisor, EvolutionRound, EvolutionService
from logicdb.llm.base import StructuredModel
from logicdb.openops import CoOptimizationState
from logicdb.serving import ServingResult, ServingService


class LogicDB:
    """One runtime with request-local serving and causal database evolution."""

    def __init__(
        self,
        database_path: str | Path,
        model: StructuredModel,
        *,
        workload_window: int = 240,
        serving_steps: int = 10,
        threads: int = 1,
    ) -> None:
        self.backend = DuckDBBackend(database_path, threads=threads)
        self.state = CoOptimizationState()
        self.workload = WorkloadContext(workload_window)
        self.database = DatabaseContext(
            backend=self.backend.name,
            schema=self.backend.inspect_schema(),
            capabilities=self.backend.capabilities,
            state=self.state,
        )
        self.serving = ServingService(
            self.backend,
            model,
            self.database,
            self.workload,
            max_steps=serving_steps,
        )
        self.evolution = EvolutionService(self.backend, self.database, self.workload)
        self._pending: Optional[Future[EvolutionRound]] = None

    def serve(self, question: str, *, request_id: str) -> ServingResult:
        return self.serving.serve(question, request_id=request_id)

    def evolve_async(
        self, *, extra_advisors: Iterable[CandidateAdvisor] = ()
    ) -> Future[EvolutionRound]:
        if self._pending and not self._pending.done():
            raise RuntimeError("an evolution round is already running")
        self._pending = self.evolution.submit(extra_advisors=extra_advisors)
        return self._pending

    def publish_ready(self, round_: Optional[EvolutionRound] = None) -> EvolutionRound:
        selected = round_
        if selected is None:
            if self._pending is None:
                raise RuntimeError("no evolution round is available")
            selected = self._pending.result()
        return self.evolution.publish(selected)

    def close(self) -> None:
        self.evolution.close()
        self.backend.close()

    def __enter__(self) -> "LogicDB":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

