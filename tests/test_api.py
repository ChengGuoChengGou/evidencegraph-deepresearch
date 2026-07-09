from pathlib import Path

from fastapi.testclient import TestClient

import evidencegraph_dr.api as api_module
from evidencegraph_dr.api import create_app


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
    assert runs[0]["query"] == "第二个任务"
