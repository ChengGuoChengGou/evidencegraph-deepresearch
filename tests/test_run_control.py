from pathlib import Path

from evidencegraph_dr.pipeline import EvidenceGraphPipeline
from evidencegraph_dr.runtime.control import RunControlStore


def test_run_control_store_persists_pause_and_cancel_requests(tmp_path):
    path = tmp_path / "control.json"
    store = RunControlStore(path)

    store.request_pause()
    assert RunControlStore(path).read().pause_requested is True

    store.clear_pause()
    assert RunControlStore(path).read().pause_requested is False

    store.request_cancel()
    assert RunControlStore(path).read().cancel_requested is True


def test_creating_run_initializes_runtime_artifacts(tmp_path):
    run = EvidenceGraphPipeline(runs_dir=tmp_path).create_run_record("test")

    assert set(("checkpoint", "control", "research_units")) <= run.output_paths.keys()
    assert Path(run.output_paths["checkpoint"]).name == "checkpoint.sqlite"
    assert Path(run.output_paths["research_units"]).name == "research_units.json"
    assert RunControlStore(run.output_paths["control"]).read().model_dump() == {
        "pause_requested": False,
        "cancel_requested": False,
    }
    assert Path(run.output_paths["control"]).exists()
