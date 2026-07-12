from pathlib import Path
import threading
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

import evidencegraph_dr.api as api_module
from evidencegraph_dr.api import create_app
from evidencegraph_dr.models import create_run
from evidencegraph_dr.runtime.control import RunControlStore
from evidencegraph_dr.storage import RunStore, read_trace


def test_api_creates_run_and_serves_artifacts(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    app = create_app(runs_dir=tmp_path)
    client = TestClient(app)

    created = client.post(
        "/api/runs",
        json={"query": "AI Agent 项目怎么写进简历", "retriever": "demo", "max_sources": 2},
    ).json()

    assert created["status"] == "completed"
    assert Path(created["output_paths"]["report"]).exists()

    artifact = client.get(f"/api/runs/{created['run_id']}/artifacts/report").json()
    assert artifact["artifact"] == "report"
    assert "研究报告" in artifact["content"]

    storm_artifact = client.get(f"/api/runs/{created['run_id']}/artifacts/storm_report").json()
    assert storm_artifact["artifact"] == "storm_report"
    assert "章节大纲" in storm_artifact["content"]

    timeline = client.get(f"/api/runs/{created['run_id']}/timeline").json()
    assert timeline["run_id"] == created["run_id"]
    assert timeline["timeline"]["phases"]


def test_dashboard_is_chinese_and_mentions_real_research(tmp_path):
    app = create_app(runs_dir=tmp_path)
    client = TestClient(app)

    response = client.get("/dashboard")

    assert response.status_code == 200
    assert "证据图深度研究" in response.text
    assert "真实搜索" in response.text
    assert "报告预览" in response.text
    assert "历史任务" in response.text
    assert "时间线" in response.text


def test_real_retriever_runs_are_created_as_background_jobs(tmp_path, monkeypatch):
    class FakeThread:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def start(self):
            return None

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(api_module, "Thread", FakeThread)
    app = create_app(runs_dir=tmp_path)
    client = TestClient(app)

    created = client.post(
        "/api/runs",
        json={"query": "真实长任务", "retriever": "agent_reach", "max_sources": 2},
    ).json()

    assert created["status"] == "created"
    assert created["retriever"] == "agent_reach"
    assert Path(created["output_paths"]["state"]).exists()


def test_api_lists_recent_runs_with_latest_first(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = create_app(runs_dir=tmp_path)
    client = TestClient(app)

    first = client.post("/api/runs", json={"query": "第一个任务", "retriever": "demo", "max_sources": 1}).json()
    second = client.post("/api/runs", json={"query": "第二个任务", "retriever": "demo", "max_sources": 1}).json()

    runs = client.get("/api/runs").json()

    assert [run["run_id"] for run in runs[:2]] == [second["run_id"], first["run_id"]]
    assert runs[0]["query"] == second["query"]


def test_api_pause_requests_control_and_returns_202(tmp_path):
    store = RunStore(tmp_path)
    run = store.save(create_run(runs_dir=tmp_path, query="pause", retriever="demo", max_sources=1))
    client = TestClient(create_app(runs_dir=tmp_path))

    response = client.post(f"/api/runs/{run.run_id}/pause")

    assert response.status_code == 202
    assert response.json()["status"] == "pause_requested"
    assert RunControlStore(run.output_paths["control"]).read().pause_requested is True


def test_api_resume_starts_one_background_resume_and_returns_202(tmp_path, monkeypatch):
    calls = []

    class FakePipeline:
        def __init__(self, **kwargs):
            pass

        def prepare_existing_runtime_paths(self, run_id):
            return RunStore(tmp_path).get(run_id)

        def resume_existing(self, run_id, *, preclaimed=False):
            assert preclaimed is True
            calls.append(run_id)

    class FakeThread:
        def __init__(self, *, target, args, **kwargs):
            self.target = target
            self.args = args

        def start(self):
            self.target(*self.args)

    pipeline = api_module.EvidenceGraphPipeline(runs_dir=tmp_path, disable_llm=True)
    run = pipeline.create_run_record("resume", retriever="demo", max_sources=1)
    RunControlStore(run.output_paths["control"]).request_pause()
    run = pipeline.run_existing(run)
    monkeypatch.setattr(api_module, "EvidenceGraphPipeline", FakePipeline)
    monkeypatch.setattr(api_module, "Thread", FakeThread)
    client = TestClient(create_app(runs_dir=tmp_path))

    response = client.post(f"/api/runs/{run.run_id}/resume")

    assert response.status_code == 202
    assert response.json()["status"] == "resume_requested"
    assert calls == [run.run_id]


def test_new_pause_after_resume_claim_is_consumed_by_preclaimed_worker(tmp_path, monkeypatch):
    pipeline = api_module.EvidenceGraphPipeline(runs_dir=tmp_path, disable_llm=True)
    run = pipeline.create_run_record("resume then pause", retriever="demo", max_sources=1)
    RunControlStore(run.output_paths["control"]).request_pause()
    run = pipeline.run_existing(run)
    assert run.status == "paused"
    captured = []

    class CapturedThread:
        def __init__(self, *, target, args, **kwargs):
            captured.append((target, args))

        def start(self):
            return None

    monkeypatch.setattr(api_module, "Thread", CapturedThread)
    client = TestClient(create_app(runs_dir=tmp_path))

    resumed = client.post(f"/api/runs/{run.run_id}/resume")
    paused_again = client.post(f"/api/runs/{run.run_id}/pause")
    target, args = captured[0]
    target(*args)

    assert resumed.status_code == paused_again.status_code == 202
    assert resumed.json()["status"] == "resume_requested"
    assert paused_again.json()["status"] == "pause_requested"
    assert RunStore(tmp_path).get(run.run_id).status == "paused"


def test_api_resume_rejects_completed_and_cancelled_runs(tmp_path):
    store = RunStore(tmp_path)
    client = TestClient(create_app(runs_dir=tmp_path))
    statuses = []
    for status in ("completed", "cancelled"):
        run = create_run(runs_dir=tmp_path, query=status, retriever="demo", max_sources=1)
        store.save(run.model_copy(update={"status": status}))
        statuses.append(client.post(f"/api/runs/{run.run_id}/resume").status_code)

    assert statuses == [409, 409]


def test_api_resume_migrates_old_runtime_paths_before_claim(tmp_path, monkeypatch):
    pipeline = api_module.EvidenceGraphPipeline(runs_dir=tmp_path, disable_llm=True)
    run = pipeline.create_run_record("legacy resume", retriever="demo", max_sources=1)
    RunControlStore(run.output_paths["control"]).request_pause()
    paused = pipeline.run_existing(run)
    legacy_paths = {
        key: value
        for key, value in paused.output_paths.items()
        if key not in {"checkpoint", "control", "research_units"}
    }
    Path(paused.output_paths["control"]).unlink()
    RunStore(tmp_path).save(paused.model_copy(update={"output_paths": legacy_paths}))
    threads = []

    class CapturedThread:
        def __init__(self, **kwargs):
            threads.append(kwargs)

        def start(self):
            return None

    monkeypatch.setattr(api_module, "Thread", CapturedThread)
    response = TestClient(create_app(runs_dir=tmp_path)).post(
        f"/api/runs/{run.run_id}/resume"
    )

    migrated = RunStore(tmp_path).get(run.run_id)
    assert response.status_code == 202
    assert response.json()["status"] == "resume_requested"
    assert {"checkpoint", "control", "research_units"} <= migrated.output_paths.keys()
    assert Path(migrated.output_paths["control"]).exists()
    assert len(threads) == 1


def test_api_resume_without_usable_checkpoint_returns_409_without_worker(tmp_path, monkeypatch):
    run = RunStore(tmp_path).save(
        create_run(
            runs_dir=tmp_path,
            query="missing checkpoint",
            retriever="demo",
            max_sources=1,
        ).model_copy(update={"status": "paused"})
    )
    thread_calls = []

    class ForbiddenThread:
        def __init__(self, **kwargs):
            thread_calls.append(kwargs)

        def start(self):
            raise AssertionError("resume worker must not start without a checkpoint")

    monkeypatch.setattr(api_module, "Thread", ForbiddenThread)

    response = TestClient(create_app(runs_dir=tmp_path)).post(
        f"/api/runs/{run.run_id}/resume"
    )

    assert response.status_code == 409
    assert "checkpoint" in response.json()["detail"].lower()
    assert RunStore(tmp_path).get(run.run_id).status == "paused"
    assert thread_calls == []


def test_api_resume_does_not_claim_created_run_or_start_worker(tmp_path, monkeypatch):
    calls = []

    class FakeThread:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def start(self):
            raise AssertionError("created runs must not start a resume worker")

    run = RunStore(tmp_path).save(
        create_run(runs_dir=tmp_path, query="created", retriever="demo", max_sources=1)
    )
    monkeypatch.setattr(api_module, "Thread", FakeThread)
    client = TestClient(create_app(runs_dir=tmp_path))

    response = client.post(f"/api/runs/{run.run_id}/resume")

    assert response.status_code == 202
    assert response.json()["status"] == "created"
    assert calls == []


def test_terminal_pause_and_cancel_leave_control_unchanged(tmp_path):
    store = RunStore(tmp_path)
    completed = create_run(runs_dir=tmp_path, query="completed", retriever="demo", max_sources=1)
    completed = store.save(completed.model_copy(update={"status": "completed"}))
    cancelled = create_run(runs_dir=tmp_path, query="cancelled", retriever="demo", max_sources=1)
    cancelled = store.save(cancelled.model_copy(update={"status": "cancelled"}))
    client = TestClient(create_app(runs_dir=tmp_path))

    pause_response = client.post(f"/api/runs/{completed.run_id}/pause")
    cancel_response = client.post(f"/api/runs/{cancelled.run_id}/cancel")

    assert pause_response.status_code == cancel_response.status_code == 202
    assert RunControlStore(completed.output_paths["control"]).read().pause_requested is False
    assert RunControlStore(cancelled.output_paths["control"]).read().cancel_requested is False


def test_failed_pause_and_cancel_do_not_create_unowned_requests(tmp_path):
    store = RunStore(tmp_path)
    pause_run = create_run(runs_dir=tmp_path, query="failed pause", retriever="demo", max_sources=1)
    pause_run = store.save(pause_run.model_copy(update={"status": "failed"}))
    cancel_run = create_run(runs_dir=tmp_path, query="failed cancel", retriever="demo", max_sources=1)
    cancel_run = store.save(cancel_run.model_copy(update={"status": "failed"}))
    client = TestClient(create_app(runs_dir=tmp_path))

    paused = client.post(f"/api/runs/{pause_run.run_id}/pause")
    cancelled = client.post(f"/api/runs/{cancel_run.run_id}/cancel")

    assert paused.status_code == cancelled.status_code == 202
    assert paused.json()["status"] == cancelled.json()["status"] == "failed"
    assert RunControlStore(pause_run.output_paths["control"]).read().pause_requested is False
    assert RunControlStore(cancel_run.output_paths["control"]).read().cancel_requested is False


def test_api_cancel_paused_run_requests_cancel_and_wakes_checkpoint_once(tmp_path, monkeypatch):
    calls = []

    class FakePipeline:
        def __init__(self, **kwargs):
            pass

        def resume_existing(self, run_id, *, preclaimed=False):
            assert preclaimed is True
            calls.append(run_id)

    class FakeThread:
        def __init__(self, *, target, args, **kwargs):
            self.target = target
            self.args = args

        def start(self):
            self.target(*self.args)

    store = RunStore(tmp_path)
    run = create_run(runs_dir=tmp_path, query="cancel", retriever="demo", max_sources=1)
    run = store.save(run.model_copy(update={"status": "paused"}))
    monkeypatch.setattr(api_module, "EvidenceGraphPipeline", FakePipeline)
    monkeypatch.setattr(api_module, "Thread", FakeThread)
    client = TestClient(create_app(runs_dir=tmp_path))

    first = client.post(f"/api/runs/{run.run_id}/cancel")
    second = client.post(f"/api/runs/{run.run_id}/cancel")

    assert first.status_code == second.status_code == 202
    assert first.json()["status"] == "cancel_requested"
    assert RunControlStore(run.output_paths["control"]).read().cancel_requested is True
    assert calls == [run.run_id]


def test_concurrent_resume_requests_across_app_instances_start_one_worker(tmp_path, monkeypatch):
    calls = []
    barrier = threading.Barrier(2)
    original_claim_resume = RunStore.claim_resume

    class FakePipeline:
        def __init__(self, **kwargs):
            pass

        def prepare_existing_runtime_paths(self, run_id):
            return RunStore(tmp_path).get(run_id)

        def resume_existing(self, run_id, *, preclaimed=False):
            assert preclaimed is True
            calls.append(run_id)

    class FakeThread:
        def __init__(self, *, target, args, **kwargs):
            self.target = target
            self.args = args

        def start(self):
            self.target(*self.args)

    def synchronized_claim_resume(self, run_id, *, output_paths=None):
        barrier.wait(timeout=2)
        return original_claim_resume(
            self,
            run_id,
            output_paths=output_paths,
        )

    pipeline = api_module.EvidenceGraphPipeline(runs_dir=tmp_path, disable_llm=True)
    run = pipeline.create_run_record("resume race", retriever="demo", max_sources=1)
    RunControlStore(run.output_paths["control"]).request_pause()
    run = pipeline.run_existing(run)
    monkeypatch.setattr(api_module, "EvidenceGraphPipeline", FakePipeline)
    monkeypatch.setattr(api_module, "Thread", FakeThread)
    monkeypatch.setattr(RunStore, "claim_resume", synchronized_claim_resume)
    clients = [TestClient(create_app(runs_dir=tmp_path)), TestClient(create_app(runs_dir=tmp_path))]

    with ThreadPoolExecutor(max_workers=2) as executor:
        responses = list(
            executor.map(lambda client: client.post(f"/api/runs/{run.run_id}/resume"), clients)
        )

    assert [response.status_code for response in responses] == [202, 202]
    assert calls == [run.run_id]


def test_background_resume_constructor_failure_marks_active_run_failed_and_traces(tmp_path, monkeypatch):
    store = RunStore(tmp_path)
    run = create_run(runs_dir=tmp_path, query="resume failure", retriever="demo", max_sources=1)
    run = store.save(run.model_copy(update={"status": "resume_requested"}))

    class FailingPipeline:
        def __init__(self, **kwargs):
            raise RuntimeError("pipeline construction failed")

    monkeypatch.setattr(api_module, "EvidenceGraphPipeline", FailingPipeline)

    api_module._resume_in_background(tmp_path, tmp_path, run.run_id, False)

    assert store.get(run.run_id).status == "failed"
    failed = read_trace(run.output_paths["trace"])[-1]
    assert failed["event_type"] == "run_failed"
    assert failed["status"] == "failed"
    assert failed["payload"]["error"] == "pipeline construction failed"


def test_background_resume_failure_does_not_overwrite_completed_run(tmp_path, monkeypatch):
    store = RunStore(tmp_path)
    run = create_run(runs_dir=tmp_path, query="completed race", retriever="demo", max_sources=1)
    run = store.save(run.model_copy(update={"status": "resume_requested"}))

    class CompletingThenFailingPipeline:
        def __init__(self, **kwargs):
            self.store = RunStore(kwargs["runs_dir"])

        def resume_existing(self, run_id, *, preclaimed=False):
            assert preclaimed is True
            current = self.store.get(run_id)
            self.store.update_status(current, "completed")
            raise RuntimeError("late resume failure")

    monkeypatch.setattr(api_module, "EvidenceGraphPipeline", CompletingThenFailingPipeline)

    api_module._resume_in_background(tmp_path, tmp_path, run.run_id, False)

    assert store.get(run.run_id).status == "completed"
    assert read_trace(run.output_paths["trace"]) == []


def test_paused_cancel_worker_startup_failure_preserves_cancel_terminal_and_traces_error(
    tmp_path,
    monkeypatch,
):
    store = RunStore(tmp_path)
    run = create_run(runs_dir=tmp_path, query="cancel wake failure", retriever="demo", max_sources=1)
    run = store.save(run.model_copy(update={"status": "cancel_requested"}))

    class FailingPipeline:
        def __init__(self, **kwargs):
            raise RuntimeError("cancel wake construction failed")

    monkeypatch.setattr(api_module, "EvidenceGraphPipeline", FailingPipeline)

    api_module._resume_in_background(
        tmp_path,
        tmp_path,
        run.run_id,
        False,
        launch_reason="paused_cancel",
    )

    assert store.get(run.run_id).status == "cancelled"
    terminal = read_trace(run.output_paths["trace"])[-1]
    assert terminal["event_type"] == "run_cancelled"
    assert terminal["status"] == "cancelled"
    assert terminal["payload"]["error"] == "cancel wake construction failed"


def test_paused_cancel_worker_failure_does_not_overwrite_normal_paused_state(
    tmp_path,
    monkeypatch,
):
    store = RunStore(tmp_path)
    run = create_run(runs_dir=tmp_path, query="normal pause", retriever="demo", max_sources=1)
    run = store.save(run.model_copy(update={"status": "paused"}))

    class FailingPipeline:
        def __init__(self, **kwargs):
            raise RuntimeError("late paused failure")

    monkeypatch.setattr(api_module, "EvidenceGraphPipeline", FailingPipeline)

    api_module._resume_in_background(
        tmp_path,
        tmp_path,
        run.run_id,
        False,
        launch_reason="paused_cancel",
    )

    assert store.get(run.run_id).status == "paused"
    assert read_trace(run.output_paths["trace"]) == []
