"""Public command-line entry points."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

from logicdb.backends import DuckDBBackend
from logicdb.context import (
    DatabaseContext,
    WorkloadContext,
    WorkloadObservation,
    advisor_projection,
)
from logicdb.evolution import EvolutionService, ModelCandidateAdvisor
from logicdb.llm.openai import OpenAIModel
from logicdb.openops import ActionFamily


def _jsonl(path: Path) -> Iterable[Mapping[str, Any]]:
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            yield value


def _sql(record: Mapping[str, Any], field: str) -> str:
    value = record.get(field)
    if value is None and field != "sql":
        value = record.get("sql")
    if value is None:
        value = record.get("query")
    return str(value or "").strip()


def validate_workloads(paths: Iterable[Path]) -> int:
    failed = False
    for path in paths:
        count = 0
        fields: set[str] = set()
        try:
            for record in _jsonl(path):
                count += 1
                fields.update(str(key) for key in record)
        except Exception as exc:
            print(f"FAIL {path}: {exc}", file=sys.stderr)
            failed = True
            continue
        print(f"OK   {path}: {count} records; fields={','.join(sorted(fields))}")
    return int(failed)


def run_olap(config_path: Path) -> int:
    config = json.loads(config_path.read_text(encoding="utf-8"))

    def configured_path(name: str, default: str = "") -> Path:
        raw = os.path.expandvars(str(config.get(name, default)))
        if "${" in raw:
            raise ValueError(f"unresolved environment variable in {name}: {raw}")
        path = Path(raw).expanduser()
        if name == "workload_path" and not path.is_absolute():
            path = (config_path.parent / path).resolve()
        return path

    database_path = configured_path("database_path")
    workload_path = configured_path("workload_path")
    output_path = configured_path("output_path", "logicdb-run.json")
    sql_field = str(config.get("sql_field", "sql"))
    window_size = int(config.get("workload_window", 240))
    trigger_every = int(config.get("evolution_every", 0))
    min_completed = int(config.get("min_completed", trigger_every or window_size))
    configured_requests = int(config.get("requests", 0))
    max_queries = int(config.get("max_queries", configured_requests))
    configured_threads = int(config.get("engine_threads", 0))
    engine_threads = max(1, configured_threads or (os.cpu_count() or 1))
    request_workers = max(1, int(config.get("request_workers", 1)))
    if request_workers != 1:
        raise ValueError("ordered workload streams require request_workers=1")
    storage_fraction = float(config.get("auxiliary_storage_fraction", 0.10))
    evolution_model_name = str(config.get("evolution_model") or "").strip()
    evolution_model = OpenAIModel(evolution_model_name) if evolution_model_name else None

    backend = DuckDBBackend(database_path, threads=engine_threads)
    query_backend = DuckDBBackend(database_path, threads=engine_threads)
    workload = WorkloadContext(window_size)
    database = DatabaseContext(
        backend="duckdb",
        schema=backend.inspect_schema(),
        capabilities=backend.capabilities,
    )
    database_mb = database_path.stat().st_size / (1024.0 * 1024.0)
    evolution = EvolutionService(
        backend,
        database,
        workload,
        budgets={
            "apply_ms": float(config.get("apply_budget_ms", 60_000.0)),
            "storage_mb": max(0.0, database_mb * storage_fraction),
            "pressure_ms": float(config.get("pressure_budget_ms", 60_000.0)),
        },
    )

    def evolution_advisors() -> tuple[ModelCandidateAdvisor, ...]:
        if evolution_model is None:
            return ()
        return tuple(
            ModelCandidateAdvisor(
                family,
                evolution_model,
                advisor_projection(family.value, database, workload),
                capabilities=backend.capabilities,
            )
            for family in (ActionFamily.SCHEMA, ActionFamily.INDEX, ActionFamily.REUSABLE)
        )
    rounds = []
    query_records = []
    completed = 0
    last_evolution = 0
    pending = None
    workload_records = []
    for position, record in enumerate(_jsonl(workload_path)):
        sql = _sql(record, sql_field)
        if not sql:
            continue
        workload_records.append((position, record, sql))
        if max_queries and len(workload_records) >= max_queries:
            break

    def record_completion(
        item: tuple[int, Mapping[str, Any], str],
        executed_sql: str,
        published_object_id: str | None,
        observation: Any,
    ) -> None:
        nonlocal completed
        position, record, sql = item
        completed += 1
        request_id = str(
            record.get("request_id")
            or record.get("qid")
            or record.get("id")
            or position
        )
        workload.append(
            WorkloadObservation(
                request_id=request_id,
                operation="execute",
                arguments={"sql": executed_sql},
                objects=observation.objects,
                elapsed_ms=observation.elapsed_ms,
                validated=observation.ok,
                result_digest=observation.result_digest,
                metadata={
                    "sql": executed_sql,
                    "request_sql": sql,
                    "published_object_id": published_object_id,
                    "phase": record.get(
                        "phase_id", record.get("phase", record.get("segment_id"))
                    ),
                    "template": record.get(
                        "template_id", record.get("template", record.get("qid"))
                    ),
                },
            )
        )
        query_records.append(
            {
                "position": position,
                "request_id": request_id,
                "elapsed_ms": observation.elapsed_ms,
                "ok": observation.ok,
                "result_digest": observation.result_digest,
                "error": observation.error,
                "published_object_id": published_object_id,
            }
        )

    run_started = time.perf_counter()
    try:
        for item in workload_records:
            # Publication is visible only between two declared requests.
            if pending is not None and pending.done():
                round_ = pending.result()
                if round_.ready:
                    evolution.publish(round_)
                rounds.append(round_.to_dict())
                pending = None

            executed_sql, published_object_id = database.route_sql(item[2])
            observation = query_backend.execute("execute", {"sql": executed_sql})
            record_completion(
                item,
                executed_sql,
                published_object_id,
                observation,
            )

            if (
                pending is None
                and trigger_every > 0
                and completed >= min_completed
                and completed - last_evolution >= trigger_every
            ):
                pending = evolution.submit(extra_advisors=evolution_advisors())
                last_evolution = completed

        if pending is not None:
            round_ = pending.result()
            if round_.ready:
                evolution.publish(round_)
            rounds.append(round_.to_dict())
    finally:
        evolution.close()
        query_backend.close()
        backend.close()
    wall_ms = (time.perf_counter() - run_started) * 1000.0
    if output_path.exists():
        raise FileExistsError(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "config": config,
                "database_size_mb": database_mb,
                "completed": completed,
                "engine_threads": engine_threads,
                "request_workers": request_workers,
                "wall_ms": wall_ms,
                "query_execution_ms": sum(item["elapsed_ms"] for item in query_records),
                "queries": sorted(query_records, key=lambda item: item["position"]),
                "evolution_rounds": rounds,
                "evolution_stage_ms": {
                    stage: sum(
                        float(round_["stage_times_ms"].get(stage, 0.0))
                        for round_ in rounds
                    )
                    for stage in (
                        "advisor_generation",
                        "target_selection",
                        "private_construction",
                        "paired_refinement",
                        "verification_publication",
                    )
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(output_path)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="logicdb")
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate-workloads", help="validate JSONL workload files")
    validate.add_argument("paths", nargs="+", type=Path)

    olap = commands.add_parser("run-olap", help="run an OLAP stream from a JSON config")
    olap.add_argument("--config", required=True, type=Path)

    demo = commands.add_parser("demo", help="run the local coupled demonstration")
    demo.add_argument("--workdir", type=Path, default=Path("logicdb-demo"))

    args = parser.parse_args(argv)
    if args.command == "validate-workloads":
        return validate_workloads(args.paths)
    if args.command == "run-olap":
        return run_olap(args.config)
    if args.command == "demo":
        from logicdb.demo import run_demo

        result = run_demo(args.workdir)
        print(json.dumps(result, indent=2, default=str))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
