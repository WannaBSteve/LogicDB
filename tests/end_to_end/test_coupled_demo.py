from pathlib import Path

from logicdb.demo import run_demo


def test_coupled_demo_runs_end_to_end(tmp_path: Path) -> None:
    result = run_demo(tmp_path / "demo")
    assert result["before_requests"] == 5
    assert result["evolution"]["ready"]
    assert result["evolution"]["published"]
    assert result["evolution"]["realization_strategy"] == "selective_private_copy"
    assert set(result["evolution"]["refined"]) == set(result["published_objects"])
    for action_id in result["evolution"]["refined"]:
        published = result["published_objects"][action_id]
        assert published["definition"]["operation"].startswith(
            "create_artifact"
        )
    assert result["published_objects"]
    assert result["after_request"]["status"] == "answered"
