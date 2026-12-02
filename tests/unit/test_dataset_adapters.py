import json
from pathlib import Path

from logicdb.evaluation import spider_requests, tabfact_requests


def test_spider_adapter_keeps_gold_outside_question(tmp_path: Path) -> None:
    database = tmp_path / "database/example"
    database.mkdir(parents=True)
    (database / "example.sqlite").touch()
    (tmp_path / "dev.json").write_text(
        json.dumps([{"db_id": "example", "question": "How many rows?", "query": "SELECT 1"}]),
        encoding="utf-8",
    )
    request = next(spider_requests(tmp_path))
    assert request.question == "How many rows?"
    assert request.gold == "SELECT 1"
    assert request.database_path == database / "example.sqlite"


def test_tabfact_validation_adapter_accepts_canonical_csv_keys(tmp_path: Path) -> None:
    split = tmp_path / "tokenized_data/val_examples.json"
    split.parent.mkdir(parents=True)
    split.write_text(
        json.dumps({"table-1.csv": [["statement"], [1], "caption"]}),
        encoding="utf-8",
    )

    request = next(tabfact_requests(tmp_path, [split]))
    assert request.state_key == "table-1.csv"
    assert request.database_path == tmp_path / "data/all_csv/table-1.csv"
    assert request.question == "statement"
    assert request.gold == 1
