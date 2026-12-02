import sqlite3
from pathlib import Path

from logicdb.evaluation import BenchmarkRequest, cooptimization_variant
from logicdb.llm import DeterministicModel
from logicdb.serving import BaseServingService, ServingService
from scripts.run_nl2analytics import _new_state


def _request(tmp_path: Path) -> BenchmarkRequest:
    source = tmp_path / "source.sqlite"
    connection = sqlite3.connect(source)
    connection.execute("CREATE TABLE sales(region TEXT, amount INTEGER)")
    connection.execute("INSERT INTO sales VALUES ('north', 10), ('south', 20)")
    connection.commit()
    connection.close()
    return BenchmarkRequest("q1", "sales", "Rank regions", source)


def _state(tmp_path: Path, variant_name: str):
    state_dir = tmp_path / variant_name
    state_dir.mkdir()
    return _new_state(
        _request(tmp_path),
        table_dataset=False,
        state_dir=state_dir,
        serving_model=DeterministicModel({}),
        workload_window=20,
        variant=cooptimization_variant(variant_name),
    )


def test_logicdb_shares_rich_workload_and_database_context(tmp_path: Path) -> None:
    state = _state(tmp_path, "logicdb")
    try:
        assert isinstance(state.serving, ServingService)
        assert state.workload is state.serving.workload_context
        assert state.workload is not state.native_workload
        assert state.database is state.serving.database_context
    finally:
        state.close()


def test_without_coupling_keeps_both_paths_but_separates_state(tmp_path: Path) -> None:
    state = _state(tmp_path, "without-coupling")
    try:
        assert isinstance(state.serving, ServingService)
        assert state.workload is state.native_workload
        assert not state.publish_to_serving
    finally:
        state.close()


def test_without_serving_uses_base_resolution_and_native_workload(tmp_path: Path) -> None:
    state = _state(tmp_path, "without-serving")
    try:
        assert isinstance(state.serving, BaseServingService)
        assert state.workload is state.native_workload
        assert state.publish_to_serving
    finally:
        state.close()
