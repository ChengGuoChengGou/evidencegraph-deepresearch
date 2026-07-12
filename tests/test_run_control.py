import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evidencegraph_dr.pipeline import EvidenceGraphPipeline
from evidencegraph_dr.runtime import control as control_module
from evidencegraph_dr.runtime.control import RunControl, RunControlStore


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
    original_replace = control_module.os.replace
    replace_started = threading.Event()
    allow_replace = threading.Event()

    def controlled_replace(source, destination):
        replace_started.set()
        allow_replace.wait()
        return original_replace(source, destination)

    monkeypatch.setattr(control_module.os, "replace", controlled_replace)
    with ThreadPoolExecutor(max_workers=1) as executor:
        writer = executor.submit(store.request_pause)
        assert replace_started.wait(timeout=2)
        try:
            old_control = RunControl.model_validate_json(path.read_text(encoding="utf-8"))
            assert old_control == RunControl()
        finally:
            allow_replace.set()
        assert writer.result(timeout=2).pause_requested is True

    new_control = RunControl.model_validate_json(path.read_text(encoding="utf-8"))
    assert new_control == RunControl(pause_requested=True)


def test_run_control_store_read_holds_lock_for_exists_and_read_text(
    tmp_path, monkeypatch
):
    path = tmp_path / "control.json"
    store = RunControlStore(path)
    store.clear_pause()
    original_exists = Path.exists
    original_read_text = Path.read_text
    actual_lock = store._lock
    lock_held = False

    class LockProbe:
        def __enter__(self):
            nonlocal lock_held
            actual_lock.acquire()
            lock_held = True

        def __exit__(self, exc_type, exc_value, traceback):
            nonlocal lock_held
            lock_held = False
            actual_lock.release()

    def checked_exists(candidate):
        if candidate == path:
            assert lock_held
        return original_exists(candidate)

    def checked_read_text(candidate, *args, **kwargs):
        if candidate == path:
            assert lock_held
        return original_read_text(candidate, *args, **kwargs)

    monkeypatch.setattr(store, "_lock", LockProbe())
    monkeypatch.setattr(Path, "exists", checked_exists)
    monkeypatch.setattr(Path, "read_text", checked_read_text)

    assert store.read() == RunControl()


def test_concurrent_pause_and_cancel_preserve_both_flags(tmp_path, monkeypatch):
    path = tmp_path / "control.json"
    store1 = RunControlStore(path)
    store2 = RunControlStore(path)
    store1.clear_pause()
    assert store1._lock is store2._lock

    original_read = store1.read
    first_read_finished = threading.Event()
    allow_first_update = threading.Event()
    cancel_started = threading.Event()

    def blocked_read():
        control = original_read()
        first_read_finished.set()
        allow_first_update.wait()
        return control

    def request_cancel():
        cancel_started.set()
        return store2.request_cancel()

    monkeypatch.setattr(store1, "read", blocked_read)
    with ThreadPoolExecutor(max_workers=2) as executor:
        pause = executor.submit(store1.request_pause)
        assert first_read_finished.wait(timeout=2)
        cancel = executor.submit(request_cancel)
        assert cancel_started.wait(timeout=2)
        allow_first_update.set()
        assert pause.result(timeout=2).pause_requested is True
        assert cancel.result(timeout=2).cancel_requested is True

    control = store1.read()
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
