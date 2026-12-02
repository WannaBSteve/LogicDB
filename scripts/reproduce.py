#!/usr/bin/env python3
"""Validate shipped workloads and dispatch a configured full-scale run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKLOAD_ROOT = ROOT / "data/workloads"
MANIFEST = json.loads((WORKLOAD_ROOT / "manifest.json").read_text(encoding="utf-8"))
WORKLOADS = {
    name: WORKLOAD_ROOT / specification["path"]
    for name, specification in MANIFEST.items()
}


def run(command: list[str]) -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        value
        for value in (str(ROOT / "src"), environment.get("PYTHONPATH", ""))
        if value
    )
    subprocess.run(command, cwd=ROOT, check=True, env=environment)


def validate_exact(name: str) -> None:
    path = WORKLOADS[name]
    digest = hashlib.sha256()
    records = 0
    observed_fields: set[str] = set()
    with path.open("rb") as source:
        for line in source:
            digest.update(line)
            if line.strip():
                records += 1
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{name}: record {records} is not an object")
                observed_fields.update(str(key) for key in value)
    specification = MANIFEST[name]
    if records != int(specification["records"]):
        raise ValueError(f"{name}: found {records} records")
    if digest.hexdigest() != specification["sha256"]:
        raise ValueError(f"{name}: SHA-256 mismatch")
    expected_fields = {str(value) for value in specification.get("fields", ())}
    if observed_fields != expected_fields:
        raise ValueError(
            f"{name}: fields {sorted(observed_fields)} do not match "
            f"{sorted(expected_fields)}"
        )
    print(f"EXACT {name}: {records} records; sha256={digest.hexdigest()}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmark", choices=["tpch", "tpcds", "job", "all"])
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="validate inputs without executing a database workload",
    )
    args = parser.parse_args()
    selected = list(WORKLOADS) if args.benchmark == "all" else [args.benchmark]
    run(
        [
            sys.executable,
            "-m",
            "logicdb.cli",
            "validate-workloads",
            *map(str, (WORKLOADS[name] for name in selected)),
        ]
    )
    for benchmark in selected:
        validate_exact(benchmark)
    if args.validate_only:
        return 0
    for benchmark in selected:
        run(
            [
                sys.executable,
                "-m",
                "logicdb.cli",
                "run-olap",
                "--config",
                str(ROOT / f"configs/{benchmark}.json"),
            ]
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
