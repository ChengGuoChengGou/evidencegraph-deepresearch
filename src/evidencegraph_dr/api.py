from __future__ import annotations

import sqlite3
from pathlib import Path
from threading import Lock, Thread
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field

from evidencegraph_dr.models import TraceEvent
from evidencegraph_dr.pipeline import EvidenceGraphPipeline
from evidencegraph_dr.storage import RunStore, TraceWriter, read_json, read_trace
from evidencegraph_dr.trace_timeline import build_timeline


class CreateRunRequest(BaseModel):
    query: str = Field(min_length=1)
    retriever: str = "agent_reach"
    max_sources: int = Field(default=5, ge=1, le=8)


def create_app(runs_dir: Path | None = None) -> FastAPI:
    root = Path(__file__).resolve().parents[2]
    resolved_runs_dir = runs_dir or root / "runs"
    store = RunStore(resolved_runs_dir)
    control_lock = Lock()
    app = FastAPI(title="EvidenceGraph DeepResearch")

    @app.get("/", include_in_schema=False)
    def index() -> RedirectResponse:
        return RedirectResponse("/dashboard")

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard() -> str:
        return _dashboard_html()

    @app.post("/api/runs")
    def create_run(payload: CreateRunRequest) -> dict[str, Any]:
        pipeline = EvidenceGraphPipeline(
            runs_dir=resolved_runs_dir,
            project_root=root,
            require_llm=payload.retriever != "demo",
        )
        try:
            query = payload.query.strip()
            if payload.retriever == "demo":
                return pipeline.run(
                    query=query,
                    retriever=payload.retriever,
                    max_sources=payload.max_sources,
                ).model_dump()

            run = pipeline.create_run_record(
                query=query,
                retriever=payload.retriever,
                max_sources=payload.max_sources,
            )
            Thread(
                target=_run_in_background,
                args=(resolved_runs_dir, root, run),
                daemon=True,
                name=f"research-run-{run.run_id}",
            ).start()
            return run.model_dump()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/runs")
    def list_runs() -> list[dict[str, Any]]:
        runs = sorted(store.list(), key=lambda run: run.updated_at, reverse=True)
        return [run.model_dump() for run in runs]

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        return _get_run_or_404(store, run_id).model_dump()

    @app.post("/api/runs/{run_id}/pause", status_code=202)
    def pause_run(run_id: str) -> dict[str, Any]:
        with control_lock:
            _get_run_or_404(store, run_id)
            updated, _, _ = store.claim_control(
                run_id,
                "pause_requested",
                from_statuses={"created", "running", "resume_requested"},
                request="pause",
            )
        return updated.model_dump()

    @app.post("/api/runs/{run_id}/resume", status_code=202)
    def resume_run(run_id: str) -> dict[str, Any]:
        with control_lock:
            existing = _get_run_or_404(store, run_id)
            if existing.status in {"completed", "cancelled"}:
                raise HTTPException(
                    status_code=409,
                    detail=f"Cannot resume {existing.status} run",
                )
            pipeline = EvidenceGraphPipeline(
                runs_dir=resolved_runs_dir,
                project_root=root,
                require_llm=existing.retriever != "demo",
            )
            prepared = pipeline.prepare_existing_runtime_paths(run_id)
            if prepared.status in {"paused", "failed"} and not _has_usable_checkpoint(prepared):
                raise HTTPException(
                    status_code=409,
                    detail="Cannot resume run without a usable checkpoint.sqlite",
                )
            run, claimed, _ = store.claim_resume(run_id)
        if claimed:
            _start_resume_thread(
                resolved_runs_dir,
                root,
                run,
                launch_reason="resume",
            )
        return run.model_dump()

    @app.post("/api/runs/{run_id}/cancel", status_code=202)
    def cancel_run(run_id: str) -> dict[str, Any]:
        with control_lock:
            _get_run_or_404(store, run_id)
            updated, claimed, previous_status = store.claim_control(
                run_id,
                "cancel_requested",
                from_statuses={
                    "created",
                    "running",
                    "pause_requested",
                    "paused",
                    "resume_requested",
                },
                request="cancel",
            )
        if claimed and previous_status == "paused":
            _start_resume_thread(
                resolved_runs_dir,
                root,
                updated,
                launch_reason="paused_cancel",
            )
        return updated.model_dump()

    @app.get("/api/runs/{run_id}/trace")
    def get_trace(run_id: str) -> dict[str, Any]:
        run = _get_run_or_404(store, run_id)
        return {"run_id": run_id, "events": read_trace(run.output_paths["trace"])}

    @app.get("/api/runs/{run_id}/timeline")
    def get_timeline(run_id: str) -> dict[str, Any]:
        run = _get_run_or_404(store, run_id)
        return {"run_id": run_id, "timeline": build_timeline(read_trace(run.output_paths["trace"]))}

    @app.get("/api/runs/{run_id}/artifacts/{artifact}")
    def get_artifact(run_id: str, artifact: str) -> dict[str, Any]:
        run = _get_run_or_404(store, run_id)
        if artifact not in run.output_paths:
            raise HTTPException(status_code=404, detail=f"Unknown artifact: {artifact}")

        path = Path(run.output_paths[artifact])
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Artifact not found: {artifact}")

        if path.suffix == ".json":
            content: Any = read_json(path)
        else:
            content = path.read_text(encoding="utf-8")
        return {"run_id": run_id, "artifact": artifact, "content": content}

    return app


def _run_in_background(runs_dir: Path, project_root: Path, run) -> None:
    pipeline = EvidenceGraphPipeline(
        runs_dir=runs_dir,
        project_root=project_root,
        require_llm=run.retriever != "demo",
    )
    pipeline.run_existing(run)


def _resume_in_background(
    runs_dir: Path,
    project_root: Path,
    run_id: str,
    require_llm: bool,
    launch_reason: str = "resume",
) -> None:
    try:
        pipeline = EvidenceGraphPipeline(
            runs_dir=runs_dir,
            project_root=project_root,
            require_llm=require_llm,
        )
        pipeline.resume_existing(run_id, preclaimed=True)
    except Exception as exc:
        store = RunStore(runs_dir)
        try:
            run, claimed, current_status = store.transition_status(
                run_id,
                "failed",
                from_statuses=_owned_worker_statuses(launch_reason),
            )
        except FileNotFoundError:
            return
        if claimed:
            TraceWriter(run.output_paths["trace"]).append(
                TraceEvent(
                    run_id=run_id,
                    phase="run",
                    event_type="run_failed",
                    message=str(exc),
                    status="failed",
                    payload={
                        "error": str(exc),
                        "operation": "resume",
                        "launch_reason": launch_reason,
                    },
                )
            )
        elif current_status == "cancel_requested":
            run, cancelled, _ = store.transition_status(
                run_id,
                "cancelled",
                from_statuses={"cancel_requested"},
            )
            if cancelled:
                TraceWriter(run.output_paths["trace"]).append(
                    TraceEvent(
                        run_id=run_id,
                        phase="run",
                        event_type="run_cancelled",
                        message="cancel_requested",
                        status="cancelled",
                        payload={
                            "error": str(exc),
                            "operation": "resume",
                            "launch_reason": launch_reason,
                            "worker_outcome": "failed",
                        },
                    )
                )


def _start_resume_thread(
    runs_dir: Path,
    project_root: Path,
    run,
    *,
    launch_reason: str,
) -> None:
    Thread(
        target=_resume_in_background,
        args=(
            runs_dir,
            project_root,
            run.run_id,
            run.retriever != "demo",
            launch_reason,
        ),
        daemon=True,
        name=f"research-resume-{run.run_id}",
    ).start()


def _owned_worker_statuses(launch_reason: str) -> set[str]:
    if launch_reason == "paused_cancel":
        return {"running", "pause_requested", "resume_requested"}
    return {"resume_requested", "running", "pause_requested"}


def _has_usable_checkpoint(run) -> bool:
    checkpoint_path = Path(run.output_paths["checkpoint"])
    if not checkpoint_path.is_file():
        return False
    try:
        connection = sqlite3.connect(f"file:{checkpoint_path}?mode=ro", uri=True)
        try:
            row = connection.execute(
                "SELECT 1 FROM checkpoints WHERE thread_id = ? LIMIT 1",
                (run.run_id,),
            ).fetchone()
        finally:
            connection.close()
    except sqlite3.Error:
        return False
    return row is not None


def _get_run_or_404(store: RunStore, run_id: str):
    try:
        return store.get(run_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}") from exc


def _dashboard_html() -> str:
    return """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>证据图深度研究</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f6f7f9;
      --panel: #ffffff;
      --text: #172026;
      --muted: #687380;
      --line: #dfe4ea;
      --accent: #176b87;
      --accent-2: #2f8f6f;
      --danger: #b42318;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Microsoft YaHei", "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    header {
      padding: 24px 32px 16px;
      border-bottom: 1px solid var(--line);
      background: #fff;
    }
    h1 { margin: 0; font-size: 28px; }
    .subtitle { margin-top: 8px; color: var(--muted); line-height: 1.55; }
    main {
      display: grid;
      grid-template-columns: 390px minmax(0, 1fr);
      gap: 16px;
      padding: 16px 32px 32px;
    }
    section {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
    }
    h2 { margin: 0 0 14px; font-size: 18px; }
    label { display: block; margin: 12px 0 6px; color: var(--muted); font-size: 13px; }
    textarea, select, input {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 10px;
      font: inherit;
      background: #fff;
      color: var(--text);
    }
    textarea { min-height: 120px; resize: vertical; }
    button {
      margin-top: 14px;
      width: 100%;
      border: 0;
      border-radius: 6px;
      padding: 11px 14px;
      background: var(--accent);
      color: white;
      font-weight: 700;
      cursor: pointer;
    }
    button:disabled { opacity: .65; cursor: wait; }
    .tabs { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
    .tabs button {
      width: auto;
      margin: 0;
      background: #edf3f5;
      color: var(--accent);
      padding: 8px 10px;
      font-weight: 600;
    }
    .tabs button.active { background: var(--accent); color: white; }
    .status {
      margin-top: 12px;
      padding: 10px;
      border-radius: 6px;
      background: #f3f6f8;
      color: var(--muted);
      min-height: 42px;
      line-height: 1.5;
    }
    .status.error { color: var(--danger); background: #fff4f2; }
    #preview {
      min-height: 600px;
      white-space: pre-wrap;
      line-height: 1.68;
      overflow: auto;
      background: #fcfcfd;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
    }
    .metrics {
      display: grid;
      grid-template-columns: repeat(6, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }
    .metric {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      background: #fbfcfc;
    }
    .metric strong { display: block; font-size: 22px; color: var(--accent-2); }
    .history {
      margin-top: 16px;
      border-top: 1px solid var(--line);
      padding-top: 14px;
    }
    .run-list {
      display: grid;
      gap: 8px;
      max-height: 360px;
      overflow: auto;
    }
    .run-item {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 10px;
      background: #fbfcfc;
      cursor: pointer;
    }
    .run-item.active { border-color: var(--accent); background: #edf7f5; }
    .run-title { font-weight: 700; line-height: 1.35; }
    .run-meta { margin-top: 6px; color: var(--muted); font-size: 12px; }
    @media (max-width: 900px) {
      main { grid-template-columns: 1fr; padding: 14px; }
      header { padding: 20px 14px 12px; }
      .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
  </style>
</head>
<body>
  <header>
    <h1>证据图深度研究</h1>
    <div class="subtitle">真实搜索、网页正文抽取、LLM 证据综合、Claim Graph、Trace 和 Eval。默认使用 Agent-Reach / Exa + OpenAI-compatible LLM。</div>
  </header>
  <main>
    <section>
      <h2>创建研究任务</h2>
      <label for="query">研究问题</label>
      <textarea id="query">研究当前计算机就业情况，给出对普通本科学生的求职建议</textarea>
      <label for="retriever">Retriever</label>
      <select id="retriever">
        <option value="agent_reach" selected>Agent-Reach / Exa 真实检索</option>
        <option value="demo">Demo 测试来源</option>
      </select>
      <label for="maxSources">来源数量</label>
      <input id="maxSources" type="number" min="1" max="8" value="5" />
      <button id="createBtn">创建研究任务</button>
      <div class="status" id="status">等待创建任务。真实模式需要服务端配置 OPENAI_API_KEY、OPENAI_BASE_URL、OPENAI_MODEL，并配置 mcporter Exa。</div>
      <div class="history">
        <h2>历史任务</h2>
        <div class="run-list" id="runList">正在加载...</div>
      </div>
    </section>
    <section>
      <h2>报告预览</h2>
      <div class="metrics">
        <div class="metric"><span>Judge 总分</span><strong id="judgeScore">-</strong></div>
        <div class="metric"><span>引用准确率</span><strong id="citationAccuracy">-</strong></div>
        <div class="metric"><span>污染风险</span><strong id="leakageRisk">-</strong></div>
        <div class="metric"><span>来源质量</span><strong id="sourceQuality">-</strong></div>
        <div class="metric"><span>缺失点</span><strong id="missingPoints">-</strong></div>
        <div class="metric"><span>LLM Calls</span><strong id="llmCalls">-</strong></div>
      </div>
      <div class="tabs">
        <button class="active" data-artifact="report">报告</button>
        <button data-artifact="storm_report">STORM 报告</button>
        <button data-artifact="sources">来源</button>
        <button data-artifact="evidence_cards">证据卡片</button>
        <button data-artifact="claim_graph">Claim Graph</button>
        <button data-artifact="eval">测评</button>
        <button data-artifact="timeline">时间线</button>
        <button data-artifact="trace">Trace</button>
      </div>
      <pre id="preview">创建任务后，这里会展示 LLM 生成的带引用研究报告。</pre>
    </section>
  </main>
  <script>
    let currentRunId = null;

    const statusEl = document.getElementById("status");
    const previewEl = document.getElementById("preview");
    const createBtn = document.getElementById("createBtn");
    const runListEl = document.getElementById("runList");

    async function createRun() {
      createBtn.disabled = true;
      statusEl.classList.remove("error");
      statusEl.textContent = "正在创建任务...";
      try {
        const response = await fetch("/api/runs", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            query: document.getElementById("query").value,
            retriever: document.getElementById("retriever").value,
            max_sources: Number(document.getElementById("maxSources").value)
          })
        });
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.detail || JSON.stringify(payload));
        currentRunId = payload.run_id;
        await loadRuns();
        statusEl.textContent = `任务已创建：${payload.run_id}。正在后台执行...`;
        await pollRunUntilFinished(payload.run_id);
      } catch (error) {
        statusEl.classList.add("error");
        statusEl.textContent = `执行失败：${error.message || error}`;
      } finally {
        createBtn.disabled = false;
      }
    }

    async function pollRunUntilFinished(runId) {
      for (let attempt = 0; attempt < 180; attempt++) {
        const response = await fetch(`/api/runs/${runId}`);
        const run = await response.json();
        const traceResponse = await fetch(`/api/runs/${runId}/trace`);
        const tracePayload = await traceResponse.json();
        const lastEvent = (tracePayload.events || []).slice(-1)[0];
        statusEl.textContent = `状态：${run.status}${lastEvent ? " / " + lastEvent.message : ""}`;

        if (run.status === "completed") {
          await loadRuns();
          await loadMetrics();
          await loadArtifact("report");
          return;
        }
        if (run.status === "failed") {
          throw new Error(lastEvent?.message || "后台任务失败");
        }
        await new Promise(resolve => setTimeout(resolve, 2000));
      }
      throw new Error("任务仍在执行，请稍后在任务列表或 Trace 中查看。");
    }

    async function loadRuns() {
      const response = await fetch("/api/runs");
      const runs = await response.json();
      if (!runs.length) {
        runListEl.textContent = "暂无历史任务。";
        return;
      }
      runListEl.innerHTML = "";
      runs.slice(0, 20).forEach(run => {
        const item = document.createElement("div");
        item.className = `run-item${run.run_id === currentRunId ? " active" : ""}`;
        item.innerHTML = [
          `<div class="run-title">${escapeHtml(run.query)}</div>`,
          `<div class="run-meta">${run.status} / ${run.retriever} / ${new Date(run.updated_at).toLocaleString()}</div>`
        ].join("");
        item.addEventListener("click", () => selectRun(run.run_id));
        runListEl.appendChild(item);
      });
    }

    async function selectRun(runId) {
      currentRunId = runId;
      statusEl.classList.remove("error");
      const response = await fetch(`/api/runs/${runId}`);
      const run = await response.json();
      statusEl.textContent = `已选择任务：${run.status} / ${run.run_id}`;
      await loadRuns();
      if (run.status === "completed") {
        await loadMetrics();
        await loadArtifact("report");
      } else {
        await loadArtifact("trace");
      }
    }

    async function loadMetrics() {
      const response = await fetch(`/api/runs/${currentRunId}/artifacts/eval`);
      const payload = await response.json();
      const evalData = payload.content || {};
      const judge = evalData.judge_eval || {};
      const citation = evalData.citation_eval || {};
      const trajectory = evalData.trajectory_eval || {};
      const leakage = evalData.leakage_risk || {};
      const sourceQuality = evalData.source_quality || {};
      document.getElementById("judgeScore").textContent = formatNumber(judge.overall_score);
      document.getElementById("citationAccuracy").textContent = formatNumber(citation.citation_accuracy_proxy);
      document.getElementById("leakageRisk").textContent = leakage.risk_level || "-";
      document.getElementById("sourceQuality").textContent = formatNumber(sourceQuality.avg_source_quality);
      document.getElementById("missingPoints").textContent = (judge.missing_points || []).length;
      document.getElementById("llmCalls").textContent = trajectory.llm_calls ?? "-";
    }

    function formatNumber(value) {
      if (typeof value !== "number") return "-";
      return Number.isInteger(value) ? String(value) : value.toFixed(2);
    }

    async function loadArtifact(artifact) {
      if (!currentRunId) {
        previewEl.textContent = "请先创建研究任务。";
        return;
      }
      document.querySelectorAll(".tabs button").forEach(button => {
        button.classList.toggle("active", button.dataset.artifact === artifact);
      });
      const url = artifact === "trace"
        ? `/api/runs/${currentRunId}/trace`
        : artifact === "timeline"
          ? `/api/runs/${currentRunId}/timeline`
        : `/api/runs/${currentRunId}/artifacts/${artifact}`;
      const response = await fetch(url);
      const payload = await response.json();
      previewEl.textContent = typeof payload.content === "string"
        ? payload.content
        : artifact === "timeline"
          ? formatTimeline(payload.timeline)
        : artifact === "eval"
          ? formatEval(payload.content)
          : JSON.stringify(payload.content || payload.events, null, 2);
    }

    function formatTimeline(timeline) {
      const phases = timeline?.phases || [];
      return [
        `总耗时：${timeline?.total_duration_seconds ?? 0}s`,
        "",
        ...phases.flatMap(phase => [
          `## ${phase.phase}`,
          `耗时：${phase.duration_seconds}s / 事件数：${phase.event_count}`,
          ...phase.events.map(event => `- ${event.event_type}: ${event.message}`),
          "",
        ])
      ].join("\\n");
    }

    function formatEval(evalData) {
      const basic = evalData.basic_metrics || evalData;
      const citation = evalData.citation_eval || {};
      const judge = evalData.judge_eval || {};
      const trajectory = evalData.trajectory_eval || {};
      const leakage = evalData.leakage_risk || {};
      const sourceQuality = evalData.source_quality || {};
      const benchmark = evalData.benchmark_reference || {};
      return [
        "## 基础指标",
        `证据数：${basic.evidence_count ?? "-"}`,
        `Claim 支撑率：${basic.claim_support_ratio ?? "-"}`,
        `引用覆盖率：${basic.citation_coverage ?? "-"}`,
        `来源多样性：${basic.source_diversity ?? "-"}`,
        `平均证据置信度：${basic.avg_evidence_confidence ?? "-"}`,
        `平均来源质量：${sourceQuality.avg_source_quality ?? "-"}`,
        `低质量来源数：${sourceQuality.low_quality_count ?? "-"}`,
        "",
        "## 引用评测",
        `引用准确率 Proxy：${citation.citation_accuracy_proxy ?? "-"}`,
        `有效引用数：${citation.valid_citation_count ?? "-"}`,
        `弱引用：${JSON.stringify(citation.weak_citations || [], null, 2)}`,
        "",
        "## LLM-as-Judge / 启发式 Judge",
        `总体分：${judge.overall_score ?? "-"}`,
        `Rubric：${JSON.stringify(judge.rubric || {}, null, 2)}`,
        `缺失点：${JSON.stringify(judge.missing_points || [], null, 2)}`,
        `弱结论：${JSON.stringify(judge.weak_claims || [], null, 2)}`,
        "",
        "## 研究轨迹",
        `Retriever：${trajectory.retriever ?? "-"}`,
        `Tool Calls：${trajectory.tool_calls ?? "-"}`,
        `LLM Calls：${trajectory.llm_calls ?? "-"}`,
        `Search Queries：${JSON.stringify(trajectory.search_queries || [], null, 2)}`,
        `Accepted Sources：${JSON.stringify(trajectory.accepted_sources || [], null, 2)}`,
        "",
        "## 搜索污染风险",
        `风险等级：${leakage.risk_level ?? "-"}`,
        `风险信号：${JSON.stringify(leakage.signals || [], null, 2)}`,
        "",
        "## 来源质量门控",
        `高质量来源：${sourceQuality.high_quality_count ?? "-"}`,
        `中质量来源：${sourceQuality.medium_quality_count ?? "-"}`,
        `低质量来源：${sourceQuality.low_quality_count ?? "-"}`,
        `低质量来源列表：${JSON.stringify(sourceQuality.low_quality_sources || [], null, 2)}`,
        "",
        "## 开源评测参考",
        `参考项目：${JSON.stringify(benchmark.inspired_by || [], null, 2)}`,
        `本地数据集：${benchmark.local_dataset ?? "-"}`,
        `Pass@K Ready：${benchmark.pass_at_k_ready ?? false}`,
      ].join("\\n");
    }

    function escapeHtml(value) {
      return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;");
    }

    createBtn.addEventListener("click", createRun);
    document.querySelectorAll(".tabs button").forEach(button => {
      button.addEventListener("click", () => loadArtifact(button.dataset.artifact));
    });
    loadRuns();
  </script>
</body>
</html>"""
