#!/usr/bin/env python3
"""Validate reference result tables and their derived values."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "reference"
RECORDS = ROOT / "results" / "records"
CONFIGS = ROOT / "configs"


def rows(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def record_rows(name: str) -> list[dict[str, str]]:
    with (RECORDS / name).open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def close(left: float, right: float, tolerance: float = 1e-5) -> bool:
    return abs(left - right) <= tolerance * max(1.0, abs(left), abs(right))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_tpch_records(
    olap_by_workload: dict[str, dict[str, dict[str, str]]],
    drift_values: dict[str, str],
) -> None:
    run = json.loads((RECORDS / "tpch_run.json").read_text(encoding="utf-8"))
    phases = record_rows("tpch_phase_latency.csv")
    templates = record_rows("tpch_template_latency.csv")
    request_excerpt = [
        json.loads(line)
        for line in (RECORDS / "tpch_request_excerpt.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    workload_path = ROOT / run["workload"]["path"]
    workload = [json.loads(line) for line in workload_path.read_text(encoding="utf-8").splitlines()]

    if digest(workload_path) != run["workload"]["sha256"]:
        raise ValueError("TPC-H record uses an unexpected workload")
    if len(workload) != run["workload"]["requests"]:
        raise ValueError("TPC-H request count does not match the run record")

    excerpt_ids = run["records"]["request_excerpt"]["selection"]["request_ids"]
    if [row["request_id"] for row in request_excerpt] != excerpt_ids:
        raise ValueError("TPC-H request excerpt does not match its selection")
    for row in request_excerpt:
        request = workload[row["request_id"]]
        for field in ("request_id", "phase_id", "template_id", "seed"):
            if row[field] != request[field]:
                raise ValueError(f"TPC-H request excerpt has an inconsistent {field}")
        if row["status"] != "ok" or min(
            row["duckdb_elapsed_ms"], row["logicdb_elapsed_ms"]
        ) <= 0:
            raise ValueError("TPC-H request excerpt contains an invalid measurement")
        if row["logicdb_active_reusable_computations"] < 0:
            raise ValueError("TPC-H request excerpt contains an invalid object count")

    phase_shape: dict[int, tuple[int, int]] = {}
    for item in workload:
        phase_id = int(item["phase_id"])
        template_id = int(item["template_id"])
        if phase_id in phase_shape and phase_shape[phase_id][0] != template_id:
            raise ValueError(f"TPC-H phase {phase_id} contains multiple templates")
        phase_shape[phase_id] = (template_id, phase_shape.get(phase_id, (template_id, 0))[1] + 1)
    template_counts: dict[int, int] = {}
    for item in workload:
        template_id = int(item["template_id"])
        template_counts[template_id] = template_counts.get(template_id, 0) + 1

    if [int(row["phase_id"]) for row in phases] != list(range(run["workload"]["phases"])):
        raise ValueError("TPC-H phase records are incomplete or out of order")
    if [int(row["template_id"]) for row in templates] != list(
        range(1, run["workload"]["templates"] + 1)
    ):
        raise ValueError("TPC-H template records are incomplete or out of order")
    for row in phases:
        phase_id = int(row["phase_id"])
        if (int(row["template_id"]), int(row["requests"])) != phase_shape[phase_id]:
            raise ValueError(f"TPC-H phase {phase_id} does not match the workload")
    for row in templates:
        template_id = int(row["template_id"])
        if int(row["requests"]) != template_counts[template_id]:
            raise ValueError(f"TPC-H template {template_id} does not match the workload")

    for row in phases + templates:
        duckdb_ms = float(row["duckdb_query_ms"])
        logicdb_ms = float(row["logicdb_query_ms"])
        if not close(duckdb_ms / logicdb_ms, float(row["speedup"])):
            raise ValueError("TPC-H latency record has an inconsistent speedup")
        if (duckdb_ms > logicdb_ms) != (row["logicdb_faster"] == "true"):
            raise ValueError("TPC-H latency record has an inconsistent comparison")

    phase_duckdb_s = sum(float(row["duckdb_query_ms"]) for row in phases) / 1000.0
    phase_logicdb_s = sum(float(row["logicdb_query_ms"]) for row in phases) / 1000.0
    template_duckdb_s = sum(float(row["duckdb_query_ms"]) for row in templates) / 1000.0
    template_logicdb_s = sum(float(row["logicdb_query_ms"]) for row in templates) / 1000.0
    measurements = run["measurements"]
    if not close(phase_duckdb_s, template_duckdb_s) or not close(
        phase_logicdb_s, template_logicdb_s
    ):
        raise ValueError("TPC-H phase and template records cover different measurements")
    if not close(phase_duckdb_s, measurements["duckdb"]["query_execution_s"]) or not close(
        phase_logicdb_s, measurements["logicdb"]["query_execution_s"]
    ):
        raise ValueError("TPC-H record totals do not match the run record")
    if not close(
        measurements["duckdb"]["query_execution_s"]
        + measurements["duckdb"]["runner_overhead_s"],
        measurements["duckdb"]["total_s"],
    ):
        raise ValueError("TPC-H DuckDB run record does not decompose to the total")
    if not close(
        measurements["logicdb"]["query_execution_s"]
        + measurements["logicdb"]["request_boundary_s"],
        measurements["logicdb"]["total_s"],
    ):
        raise ValueError("TPC-H LogicDB run record does not decompose to the total")
    if not close(
        measurements["duckdb"]["total_s"] / measurements["logicdb"]["total_s"],
        measurements["logicdb"]["speedup"],
    ):
        raise ValueError("TPC-H run record has an inconsistent total speedup")

    reference = olap_by_workload["TPC-H"]
    if not close(measurements["duckdb"]["total_s"], float(reference["DuckDB"]["total_s"])):
        raise ValueError("TPC-H DuckDB record does not match the reference result")
    if not close(measurements["logicdb"]["total_s"], float(reference["LogicDB"]["total_s"])):
        raise ValueError("TPC-H LogicDB record does not match the reference result")

    faster_phases = sum(row["logicdb_faster"] == "true" for row in phases)
    faster_templates = sum(row["logicdb_faster"] == "true" for row in templates)
    fastest = max(templates, key=lambda row: float(row["speedup"]))
    regressing = [row for row in templates if row["logicdb_faster"] == "false"]
    if len(regressing) != 1:
        raise ValueError("TPC-H records must identify one regressing template")
    regression_change = (
        float(regressing[0]["logicdb_query_ms"]) / float(regressing[0]["duckdb_query_ms"]) - 1.0
    ) * 100.0
    expected_drift = {
        "total_phases": str(len(phases)),
        "faster_phases": str(faster_phases),
        "total_templates": str(len(templates)),
        "faster_templates": str(faster_templates),
        "maximum_template_speedup": f"{float(fastest['speedup']):.2f}",
        "regressing_template": f"T{regressing[0]['template_id']}",
        "regressing_template_latency_change": f"{regression_change:.2f}",
    }
    if any(drift_values.get(key) != value for key, value in expected_drift.items()):
        raise ValueError("TPC-H records do not reproduce the workload-drift results")

    record_manifest = json.loads((RECORDS / "manifest.json").read_text(encoding="utf-8"))
    expected_files = {
        "tpch_run.json",
        "tpch_request_excerpt.jsonl",
        "tpch_phase_latency.csv",
        "tpch_template_latency.csv",
    }
    if set(record_manifest["files"]) != expected_files:
        raise ValueError("record manifest does not cover the execution records")
    for name, specification in record_manifest["files"].items():
        if digest(RECORDS / name) != specification["sha256"]:
            raise ValueError(f"{name}: SHA-256 mismatch")
    for specification in run["records"].values():
        path = ROOT / specification["path"]
        if digest(path) != specification["sha256"]:
            raise ValueError(f"{path.name}: run-record SHA-256 mismatch")


def main() -> int:
    analytical = rows("analytical_quality.csv")
    heterogeneous = rows("heterogeneous_analytics.csv")
    olap = rows("olap_performance.csv")
    engines = rows("olap_engines.csv")
    cost = rows("evolution_cost.csv")
    drift = rows("workload_drift.csv")
    safeguards = rows("evolution_safeguards.csv")
    family = rows("evolution_family_ablation.csv")
    coupling = rows("cooptimization_ablation.csv")
    if not all(
        (analytical, heterogeneous, olap, engines, cost, drift, safeguards, family, coupling)
    ):
        raise ValueError("a reference result table is empty")

    for benchmark, engine_threads in {"tpch": 0, "tpcds": 8, "job": 8}.items():
        config = json.loads((CONFIGS / f"{benchmark}.json").read_text(encoding="utf-8"))
        expected = {
            "workload_window": 240,
            "evolution_every": 320,
            "auxiliary_storage_fraction": 0.10,
            "engine_threads": engine_threads,
            "request_workers": 1,
        }
        if any(config.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{benchmark}: unexpected reference configuration")

    by_workload: dict[str, dict[str, dict[str, str]]] = {}
    for row in olap:
        by_workload.setdefault(row["workload"], {})[row["system"]] = row
    expected = {"TPC-H": 1.525001, "TPC-DS": 1.970327, "JOB": 2.221537}
    for workload, speedup in expected.items():
        baseline = float(by_workload[workload]["DuckDB"]["total_s"])
        logicdb = float(by_workload[workload]["LogicDB"]["total_s"])
        reported = float(by_workload[workload]["LogicDB"]["speedup"])
        if not close(baseline / logicdb, speedup) or not close(reported, speedup):
            raise ValueError(f"{workload}: inconsistent speedup")

    tpch = by_workload["TPC-H"]["LogicDB"]
    if not close(
        float(tpch["execution_s"]) + float(tpch["request_boundary_s"]),
        float(tpch["total_s"]),
    ):
        raise ValueError("TPC-H LogicDB time does not decompose to the total")

    engine_groups: dict[str, list[dict[str, str]]] = {}
    for row in engines:
        engine_groups.setdefault(row["workload"], []).append(row)
    for workload, group in engine_groups.items():
        baseline = next(float(row["total_s"]) for row in group if row["system"] == "DuckDB")
        for row in group:
            if not close(baseline / float(row["total_s"]), float(row["relative_to_duckdb"])):
                raise ValueError(f"{workload}/{row['system']}: inconsistent relative value")

    cost_totals: dict[str, float] = {}
    for row in cost:
        cost_totals[row["workload"]] = cost_totals.get(row["workload"], 0.0) + float(
            row["seconds"]
        )
    for workload, expected_total in {
        "TPC-H": 361.936304,
        "TPC-DS": 84.510013,
        "JOB": 69.241214,
    }.items():
        if not close(cost_totals.get(workload, 0.0), expected_total):
            raise ValueError(f"{workload}: inconsistent evolution cost total")

    drift_values = {row["measure"]: row["value"] for row in drift}
    for measure, value in {
        "total_phases": "80",
        "faster_phases": "60",
        "total_templates": "22",
        "faster_templates": "21",
        "maximum_template_speedup": "14.72",
        "regressing_template": "T2",
        "regressing_template_latency_change": "4.69",
    }.items():
        if drift_values.get(measure) != value:
            raise ValueError(f"missing workload-drift result: {measure}")
    validate_tpch_records(by_workload, drift_values)

    if sum(int(row["assessed"]) for row in safeguards) != 168:
        raise ValueError("unexpected assessed-action count")
    if sum(int(row["rejected"]) for row in safeguards) != 91:
        raise ValueError("unexpected rejected-action count")
    if sum(int(row["measured"]) for row in safeguards) != 77:
        raise ValueError("unexpected measured-action count")
    if sum(int(row["removed"]) for row in safeguards) != 33:
        raise ValueError("unexpected refined-action count")
    if sum(int(row["rollbacks"]) for row in safeguards) != 7:
        raise ValueError("unexpected rollback count")
    storage = {
        row["workload"]: float(row["peak_auxiliary_storage_percent"])
        for row in safeguards
    }
    if storage != {"TPC-H": 4.37, "TPC-DS": 0.40, "JOB": 0.029}:
        raise ValueError("unexpected peak auxiliary storage")

    analytical_values = {
        (row["benchmark"], row["model"], row["approach"], row["metric"]): float(row["value"])
        for row in analytical
    }
    for key, value in {
        ("Spider", "GPT-5-mini", "LogicDB", "EX"): 87.4,
        ("Spider", "GPT-5-mini", "LogicDB", "TS"): 84.6,
        ("BIRD", "GPT-5-mini", "LogicDB", "EX"): 63.2,
        ("WTQ", "GPT-5-mini", "LogicDB", "Accuracy"): 74.3,
        ("TabFact", "GPT-5-mini", "LogicDB", "Accuracy"): 89.6,
    }.items():
        if analytical_values.get(key) != value:
            raise ValueError(f"missing key analytical result: {key}")

    coupling_values = {
        (row["benchmark"], row["variant"], row["study"]): (
            float(row["accuracy"]),
            float(row["latency_s_per_request"]),
        )
        for row in coupling
    }
    for key, value in {
        ("Spider", "w/o both", "component"): (78.2, 34.19),
        ("BIRD", "w/o serving", "component"): (48.5, 45.11),
        ("Spider", "LogicDB", "directional"): (87.4, 30.98),
        ("BIRD", "LogicDB", "directional"): (63.2, 42.92),
    }.items():
        if coupling_values.get(key) != value:
            raise ValueError(f"missing co-optimization result: {key}")

    family_values = {
        (row["workload"], row["configuration"]): float(row["completion_s"])
        for row in family
    }
    if family_values.get(("JOB", "LogicDB")) != 72.4:
        raise ValueError("missing JOB operation-family result")

    manifest = json.loads((RESULTS / "manifest.json").read_text(encoding="utf-8"))
    if set(manifest["files"]) != {
        "analytical_quality.csv",
        "heterogeneous_analytics.csv",
        "olap_performance.csv",
        "olap_engines.csv",
        "evolution_cost.csv",
        "workload_drift.csv",
        "evolution_safeguards.csv",
        "evolution_family_ablation.csv",
        "cooptimization_ablation.csv",
    }:
        raise ValueError("result manifest does not cover the reference tables")
    for name, specification in manifest["files"].items():
        file_digest = digest(RESULTS / name)
        if file_digest != specification["sha256"]:
            raise ValueError(f"{name}: SHA-256 mismatch")
    print("reference results and execution records: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
