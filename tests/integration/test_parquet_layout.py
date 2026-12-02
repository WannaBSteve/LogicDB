from pathlib import Path

import duckdb

from logicdb.backends import ParquetLayout, ParquetLayoutRealizer


def test_parquet_layout_builds_private_equivalent_copy(tmp_path: Path) -> None:
    source = tmp_path / "source.parquet"
    destination = tmp_path / "clustered.parquet"
    connection = duckdb.connect()
    connection.execute(
        f"COPY (SELECT i id, i % 5 bucket FROM range(100) t(i)) TO '{source}' (FORMAT PARQUET)"
    )
    connection.close()

    realizer = ParquetLayoutRealizer()
    realizer.realize(ParquetLayout(source, destination, order_by=("bucket", "id")))
    assert realizer.row_count(source) == realizer.row_count(destination) == 100
