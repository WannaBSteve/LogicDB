"""Physical layout realization for Parquet datasets through DuckDB."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import duckdb

from .duckdb import quote_identifier


@dataclass(frozen=True)
class ParquetLayout:
    source: Path
    destination: Path
    order_by: tuple[str, ...] = ()
    partition_by: tuple[str, ...] = ()
    row_group_size: int = 122_880


class ParquetLayoutRealizer:
    """Build a new physical incarnation without mutating the source files."""

    def realize(self, layout: ParquetLayout) -> Path:
        source = layout.source.resolve()
        destination = layout.destination.resolve()
        if source == destination:
            raise ValueError("private layout destination must differ from its source")
        if destination.exists():
            shutil.rmtree(destination) if destination.is_dir() else destination.unlink()
        destination.parent.mkdir(parents=True, exist_ok=True)
        source_pattern = str(source / "**/*.parquet") if source.is_dir() else str(source)
        order = ", ".join(quote_identifier(value) for value in layout.order_by)
        partition = ", ".join(quote_identifier(value) for value in layout.partition_by)
        select_sql = f"SELECT * FROM read_parquet('{source_pattern}', hive_partitioning=true)"
        if order:
            select_sql += f" ORDER BY {order}"
        options = ["FORMAT PARQUET", f"ROW_GROUP_SIZE {max(1, layout.row_group_size)}"]
        if partition:
            options.append(f"PARTITION_BY ({partition})")
        target = str(destination / "data.parquet") if layout.partition_by else str(destination)
        if layout.partition_by:
            destination.mkdir(parents=True, exist_ok=True)
        connection = duckdb.connect()
        try:
            connection.execute(f"COPY ({select_sql}) TO '{target}' ({', '.join(options)})")
        finally:
            connection.close()
        return destination

    @staticmethod
    def row_count(path: Path) -> int:
        pattern = str(path / "**/*.parquet") if path.is_dir() else str(path)
        connection = duckdb.connect()
        try:
            return int(connection.execute(f"SELECT COUNT(*) FROM read_parquet('{pattern}')").fetchone()[0])
        finally:
            connection.close()

