import threading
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


def test_run_control_store_never_publishes_partial_json(tmp_path, monkeypatch):
    path = tmp_path / "control.json"
    store = RunControlStore(path)
    store.clear_pause()
    original_write_text = Path.write_text
    partial_write_started = threading.Event()
    allow_write_to_finish = threading.Event()

    def split_target_write(self, data, *args, **kwargs):
        if self != path:
            return original_write_text(self, data, *args, **kwargs)
        midpoint = len(data) // 2
        with self.open("w", encoding=kwargs.get("encoding", "utf-8")) as stream:
            stream.write(data[:midpoint])
            stream.flush()
            partial_write_started.set()
            allow_write_to_finish.wait(timeout=2)
            stream.write(data[midpoint:])
        return len(data)

    monkeypatch.setattr(Path, "write_text", split_target_write)
    writer = threading.Thread(target=store.request_pause)
    writer.start()

    if partial_write_started.wait(timeout=0.2):
        try:
            store.read()
        finally:
            allow_write_to_finish.set()
    writer.join(timeout=2)

    assert not writer.is_alive()
    assert store.read().pause_requested is True


def test_concurrent_pause_and_cancel_preserve_both_flags(tmp_path, monkeypatch):
    path = tmp_path / "control.json"
    RunControlStore(path).clear_pause()
    original_read = RunControlStore.read
    simultaneous_reads = threading.Barrier(2)

    def synchronized_read(self):
        if self.path.resolve() == path.resolve():
            try:
                simultaneous_reads.wait(timeout=0.2)
            except threading.BrokenBarrierError:
                pass
        return original_read(self)

    monkeypatch.setattr(RunControlStore, "read", synchronized_read)
    pause_thread = threading.Thread(target=RunControlStore(path).request_pause)
    cancel_thread = threading.Thread(target=RunControlStore(path).request_cancel)
    pause_thread.start()
    cancel_thread.start()
    pause_thread.join(timeout=2)
    cancel_thread.join(timeout=2)

    assert not pause_thread.is_alive()
    assert not cancel_thread.is_alive()
    control = original_read(RunControlStore(path))
    assert control.pause_requested is True
    assert control.cancel_requested is True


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
