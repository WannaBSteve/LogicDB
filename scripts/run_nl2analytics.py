#!/usr/bin/env python3
"""Run the online-causal LogicDB protocol on NL2Analytics benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from logicdb.backends import DuckDBBackend
from logicdb.context import DatabaseContext, WorkloadContext, advisor_projection
from logicdb.evaluation import (
    VARIANTS,
    BenchmarkRequest,
    CooptimizationVariant,
    bird_requests,
    cooptimization_variant,
    import_csv_table,
    import_sqlite_database,
    spider_requests,
    tabfact_requests,
    wtq_requests,
)
from logicdb.evolution import EvolutionRound, EvolutionService, ModelCandidateAdvisor
from logicdb.llm.base import StructuredModel
from logicdb.llm.openai import OpenAIModel
from logicdb.openops import ActionFamily
from logicdb.serving import BaseServingService, ServingService


@dataclass
class OnlineState:
    backend: DuckDBBackend
    database: DatabaseContext
    workload: WorkloadContext
    native_workload: WorkloadContext
    serving: ServingService | BaseServingService
    evolution: EvolutionService
    completed: int = 0
    last_evolution_completed: int = 0
    pending: Future[EvolutionRound] | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    publish_to_serving: bool = True

    def publish_if_ready(self, *, wait: bool = False) -> None:
        if self.pending is None or (not wait and not self.pending.done()):
            return
        round_ = self.pending.result()
        if round_.ready and self.publish_to_serving:
            self.evolution.publish(round_)
        elif round_.ready:
            self.evolution.discard(round_)
        self.events.append(round_.to_dict())
        self.pending = None

    def close(self) -> None:
        self.publish_if_ready(wait=True)
        self.evolution.close()
        self.backend.close()


def _requests(args: argparse.Namespace) -> Iterable[BenchmarkRequest]:
    if args.dataset == "spider":
        return spider_requests(args.root, args.split)
    if args.dataset == "bird":
        return bird_requests(args.root, args.split)
    if args.dataset == "wtq":
        if args.split_file is None:
            raise ValueError("WTQ requires --split-file from the benchmark dataset")
        return wtq_requests(args.root, args.split_file)
    if not args.tabfact_file:
        raise ValueError("TabFact requires --tabfact-file for the evaluated split")
    files = [
        path if path.is_absolute() else args.root / path
        for path in args.tabfact_file
    ]
    return tabfact_requests(args.root, files)


def _state_path(state_dir: Path, state_key: str) -> Path:
    digest = hashlib.sha256(state_key.encode("utf-8")).hexdigest()[:16]
    return state_dir / f"state-{digest}.duckdb"


def _new_state(
    request: BenchmarkRequest,
    *,
    table_dataset: bool,
    state_dir: Path,
    serving_model: StructuredModel,
    workload_window: int,
    variant: CooptimizationVariant,
) -> OnlineState:
    database_path = _state_path(state_dir, request.state_key)
    if table_dataset:
        import_csv_table(request.database_path, database_path)
    else:
        import_sqlite_database(request.database_path, database_path)
    backend = DuckDBBackend(database_path)
    rich_workload = WorkloadContext(workload_window)
    native_workload = WorkloadContext(workload_window)
    serving_database = DatabaseContext(
        backend=backend.name,
        schema=backend.inspect_schema(),
        capabilities=backend.capabilities,
    )
    database = serving_database
    workload = (
        rich_workload
        if variant.analytical_evidence_to_evolution
        else native_workload
    )
    serving = (
        ServingService(
            backend,
            serving_model,
            serving_database,
            rich_workload,
            native_workload_context=native_workload,
        )
        if variant.sketch_guided
        else BaseServingService(
            backend,
            serving_model,
            serving_database,
            native_workload,
        )
    )
    return OnlineState(
        backend=backend,
        database=database,
        workload=workload,
        native_workload=native_workload,
        serving=serving,
        evolution=EvolutionService(backend, database, workload),
        publish_to_serving=variant.published_state_to_serving,
    )


def _model_advisors(
    state: OnlineState,
    model: StructuredModel,
) -> tuple[ModelCandidateAdvisor, ...]:
    return tuple(
        ModelCandidateAdvisor(
            family,
            model,
            advisor_projection(family.value, state.database, state.workload),
            capabilities=state.backend.capabilities,
        )
        for family in (ActionFamily.SCHEMA, ActionFamily.INDEX, ActionFamily.REUSABLE)
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["spider", "bird", "wtq", "tabfact"])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("--serving-model", default="gpt-5-mini")
    parser.add_argument("--evolution-model", default="gpt-5")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--split-file", type=Path)
    parser.add_argument("--tabfact-file", action="append", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workload-window", type=int, default=0)
    parser.add_argument("--evolution-every", type=int, default=10)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="logicdb")
    parser.add_argument("--disable-evolution", action="store_true")
    args = parser.parse_args()

    if args.disable_evolution:
        if args.variant != "logicdb":
            raise ValueError("--disable-evolution cannot be combined with --variant")
        args.variant = "without-evolution"
    variant = cooptimization_variant(args.variant)

    args.output = args.output.resolve()
    state_dir = (args.state_dir or args.output.parent / f"{args.output.stem}-state").resolve()
    if state_dir.exists() and any(state_dir.iterdir()):
        raise FileExistsError(f"state directory is not empty: {state_dir}")
    state_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    serving_model = OpenAIModel(args.serving_model)
    evolution_model = OpenAIModel(args.evolution_model) if variant.evolution_enabled else None
    states: dict[str, OnlineState] = {}
    table_dataset = args.dataset in {"wtq", "tabfact"}
    processed = 0
    try:
        with args.output.open("x", encoding="utf-8") as output:
            for request in _requests(args):
                if args.limit and processed >= args.limit:
                    break
                if request.state_key not in states:
                    states[request.state_key] = _new_state(
                        request,
                        table_dataset=table_dataset,
                        state_dir=state_dir,
                        serving_model=serving_model,
                        workload_window=args.workload_window,
                        variant=variant,
                    )
                state = states[request.state_key]
                state.publish_if_ready()
                result = state.serving.serve(
                    request.question,
                    request_id=request.request_id,
                )
                state.completed += 1
                processed += 1
                if (
                    variant.evolution_enabled
                    and args.evolution_every > 0
                    and state.completed - state.last_evolution_completed
                    >= args.evolution_every
                    and state.pending is None
                ):
                    if evolution_model is None:
                        raise RuntimeError("evolution model is unavailable")
                    state.pending = state.evolution.submit(
                        extra_advisors=_model_advisors(state, evolution_model)
                    )
                    state.last_evolution_completed = state.completed
                # Attach the benchmark reference after serving for offline scoring.
                output.write(
                    json.dumps(
                        {
                            "request_id": request.request_id,
                            "state_key": request.state_key,
                            "prediction": result.answer,
                            "reference": request.gold,
                            "status": result.status,
                            "model_calls": result.model_calls,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    finally:
        for state in states.values():
            state.close()

    summary_path = args.output.with_suffix(args.output.suffix + ".run.json")
    summary_path.write_text(
        json.dumps(
            {
                "dataset": args.dataset,
                "variant": variant.name,
                "sketch_guided": variant.sketch_guided,
                "evolution_enabled": variant.evolution_enabled,
                "analytical_evidence_to_evolution": (
                    variant.analytical_evidence_to_evolution
                ),
                "published_state_to_serving": variant.published_state_to_serving,
                "split": args.split,
                "split_files": (
                    [str(path) for path in args.tabfact_file]
                    if args.dataset == "tabfact"
                    else ([str(args.split_file)] if args.split_file else [])
                ),
                "processed": processed,
                "isolated_states": len(states),
                "serving_model": args.serving_model,
                "evolution_model": (
                    args.evolution_model if variant.evolution_enabled else None
                ),
                "workload_window": args.workload_window,
                "evolution_every": (
                    args.evolution_every if variant.evolution_enabled else None
                ),
                "evolution_rounds": sum(len(state.events) for state in states.values()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
