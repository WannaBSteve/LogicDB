"""Dataset adapters; benchmark-specific formats do not enter system core."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping


@dataclass(frozen=True)
class BenchmarkRequest:
    request_id: str
    state_key: str
    question: str
    database_path: Path
    gold: Any = None
    metadata: Mapping[str, Any] | None = None


def _first_existing(paths: Iterable[Path]) -> Path:
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError("none of the supported dataset paths exists")


def spider_requests(root: Path, split: str = "dev") -> Iterator[BenchmarkRequest]:
    records = json.loads((root / f"{split}.json").read_text(encoding="utf-8"))
    for index, record in enumerate(records):
        database = root / "database" / record["db_id"] / f"{record['db_id']}.sqlite"
        yield BenchmarkRequest(
            request_id=str(index),
            state_key=str(record["db_id"]),
            question=str(record["question"]),
            database_path=database,
            gold=record.get("query"),
        )


def bird_requests(root: Path, split: str = "dev") -> Iterator[BenchmarkRequest]:
    source = _first_existing((root / split / f"{split}.json", root / f"{split}.json"))
    records = json.loads(source.read_text(encoding="utf-8"))
    database_root = _first_existing(
        (root / split / f"{split}_databases", root / f"{split}_databases")
    )
    for index, record in enumerate(records):
        db_id = str(record["db_id"])
        yield BenchmarkRequest(
            request_id=str(index),
            state_key=db_id,
            question=str(record["question"]),
            database_path=database_root / db_id / f"{db_id}.sqlite",
            gold=record.get("SQL"),
            metadata={"evidence": record.get("evidence", "")},
        )


def wtq_requests(root: Path, split_file: Path) -> Iterator[BenchmarkRequest]:
    with split_file.open(encoding="utf-8", newline="") as source:
        for index, record in enumerate(csv.DictReader(source, delimiter="\t")):
            context = str(record.get("context") or record.get("table_id") or "")
            table = Path(context)
            if not table.is_absolute():
                table = root / table
            yield BenchmarkRequest(
                request_id=str(record.get("id") or index),
                state_key=context,
                question=str(record.get("utterance") or record.get("question") or ""),
                database_path=table,
                gold=record.get("targetValue") or record.get("answer"),
            )


def tabfact_requests(root: Path, files: Iterable[Path]) -> Iterator[BenchmarkRequest]:
    index = 0
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for table_id, value in payload.items():
            statements, labels = value[0], value[1]
            table_name = str(table_id)
            if not table_name.endswith(".csv"):
                table_name += ".csv"
            table_path = root / "data" / "all_csv" / table_name
            for statement, label in zip(statements, labels):
                yield BenchmarkRequest(
                    request_id=str(index),
                    state_key=str(table_id),
                    question=str(statement),
                    database_path=table_path,
                    gold=int(label),
                )
                index += 1
