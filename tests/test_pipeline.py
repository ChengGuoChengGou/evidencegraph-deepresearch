import asyncio
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import evidencegraph_dr.pipeline as pipeline_module
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from evidencegraph_dr.pipeline import EvidenceGraphPipeline
from evidencegraph_dr.runtime.config import ResearchBudget
from evidencegraph_dr.runtime.control import RunControlStore
from evidencegraph_dr.runtime.state import ResearchUnit
from evidencegraph_dr.runtime.tools import RuntimeTools
from evidencegraph_dr.storage import read_trace
from evidencegraph_dr.web_extract import PageReadResult


class FakeResearchLLM:
    def __init__(self):
        self.calls: list[str] = []

    def complete(self, messages, *, temperature=0.2):
        prompt = messages[-1]["content"]
        self.calls.append(prompt)
        if "生成研究计划" in prompt:
            return json.dumps(
                {
                    "question": "研究当前计算机就业情况",
                    "sub_questions": ["岗位变化是什么", "普通本科如何应对"],
                    "search_queries": ["计算机就业 2026", "软件工程 校招 要求"],
                    "method": "多来源检索后生成带引用报告",
                },
                ensure_ascii=False,
            )
        if "抽取 4-8 张证据卡片" in prompt:
            return json.dumps(
                {
                    "cards": [
                        {
                            "evidence_id": "ev-demo-001",
                            "source_url": "https://example.local/open-deep-research/1",
                            "title": "校招岗位更看重可验证项目",
                            "claim": "校招岗位更看重可验证项目，而不是只有课程作业。",
                            "quote": "企业更关注完整项目、工程能力、调试能力和真实产出。",
                            "confidence": 0.82,
                        }
                    ]
                },
                ensure_ascii=False,
            )
        if "评估研究报告质量" in prompt:
            return json.dumps(
                {
                    "overall_score": 0.82,
                    "rubric": {
                        "coverage": 0.8,
                        "factuality": 0.78,
                        "citation_validity": 0.75,
                        "depth": 0.8,
                        "actionability": 0.9,
                    },
                    "missing_points": ["缺少官方就业报告交叉验证"],
                    "weak_claims": ["AI 缺口数字需要更权威来源"],
                },
                ensure_ascii=False,
            )
        if "STORM-style Markdown 报告" in prompt:
            return "\n".join(
                [
                    "# 研究当前计算机就业情况 STORM-style 结构化报告",
                    "",
                    "## 章节大纲",
                    "1. 岗位变化是什么",
                    "2. 普通本科如何应对",
                    "3. 证据与风险",
                    "",
                    "## 正文",
                    "### 1. 岗位变化是什么",
                    "校招岗位更看重可验证项目 [src-demo-001]。",
                    "",
                    "### 2. 普通本科如何应对",
                    "普通本科学生应积累可演示项目和实习经历 [src-demo-001]。",
                    "",
                    "### 3. 证据与风险",
                    "不要只用宏观就业难下结论 [src-demo-001]。",
                    "",
                    "## 参考资料",
                    "- [src-demo-001] 示例来源：https://example.local/open-deep-research/1",
                ]
            )
        return "\n".join(
            [
                "# 研究当前计算机就业情况 研究报告",
                "",
                "## 核心结论",
                "校招岗位更看重可验证项目 [src-demo-001]。",
                "",
                "## 证据表",
                "| 来源 | 证据 |",
                "|---|---|",
                "| src-demo-001 | 企业更关注完整项目 |",
                "",
                "## 分歧与风险",
                "不要只用宏观就业难下结论。",
                "",
                "## 行动建议",
                "普通本科学生应该做能运行、能观测、能解释的项目。",
                "",
                "## 证据链与测评",
                "Claim 已由证据卡片支撑。",
            ]
        )


class StringConfidenceLLM(FakeResearchLLM):
    def complete(self, messages, *, temperature=0.2):
        prompt = messages[-1]["content"]
        self.calls.append(prompt)
        if "抽取 4-8 张证据卡片" in prompt:
            return json.dumps(
                {
                    "cards": [
                        {
                            "evidence_id": "ev-demo-001",
                            "source_url": "https://example.local/open-deep-research/1",
                            "title": "字符串置信度",
                            "claim": "LLM 可能把 confidence 写成 high。",
                            "quote": "confidence 字段需要归一化。",
                            "confidence": "high",
                        }
                    ]
                },
                ensure_ascii=False,
            )
        return super().complete(messages, temperature=temperature)


def test_pipeline_generates_evidencegraph_artifacts(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    run = EvidenceGraphPipeline(runs_dir=tmp_path).run(
        query="研究当前计算机就业情况",
        retriever="demo",
        max_sources=2,
    )

    assert run.status == "completed"
    assert run.engine == "evidencegraph_deepresearch"

    for name in [
        "workflow",
        "sources",
        "research_brief",
        "compressed_context",
        "evidence_cards",
        "claim_graph",
        "eval",
        "trace",
        "report",
        "storm_report",
        "reuse_map",
        "research_units",
    ]:
        assert Path(run.output_paths[name]).exists()

    evidence = json.loads(Path(run.output_paths["evidence_cards"]).read_text(encoding="utf-8"))
    claim_graph = json.loads(Path(run.output_paths["claim_graph"]).read_text(encoding="utf-8"))
    eval_result = json.loads(Path(run.output_paths["eval"]).read_text(encoding="utf-8"))
    sources = json.loads(Path(run.output_paths["sources"]).read_text(encoding="utf-8"))

    assert evidence[0]["source_url"]
    assert claim_graph["nodes"][0]["type"] == "claim"
    assert eval_result["basic_metrics"]["claim_support_ratio"] == 1.0
    assert "source_quality" in eval_result
    assert sources[0]["canonical_url"]
    assert sources[0]["content_hash"]
    assert sources[0]["extraction_method"] in {"jina_reader", "direct_html", "search_snippet"}
    assert isinstance(sources[0]["search_queries"], list)
    assert isinstance(sources[0]["retrieval_rounds"], list)


def test_production_pipeline_trace_distinguishes_supervisor_researcher_and_tool(tmp_path):
    run = EvidenceGraphPipeline(runs_dir=tmp_path, disable_llm=True).run(
        "runtime tracing",
        retriever="demo",
        max_sources=1,
    )

    events = [
        json.loads(line)
        for line in Path(run.output_paths["trace"]).read_text(encoding="utf-8").splitlines()
    ]
    supervisor = next(event for event in events if event.get("agent_id") == "supervisor")
    researcher = next(
        event for event in events if str(event.get("agent_id", "")).startswith("researcher-")
    )
    tool_started = next(event for event in events if event["event_type"] == "tool_started")
    tool_finished = next(
        event for event in events if event["event_type"] in {"tool_completed", "tool_failed"}
    )

    assert researcher["parent_span_id"] == supervisor["span_id"]
    assert tool_started["parent_span_id"] == researcher["span_id"]
    assert tool_started["span_id"] == tool_finished["span_id"]


def test_pipeline_records_open_deep_research_source_reuse(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    run = EvidenceGraphPipeline(runs_dir=tmp_path).run("源码复用体现", retriever="demo")
    reuse = json.loads(Path(run.output_paths["reuse_map"]).read_text(encoding="utf-8"))

    assert reuse["base_project"] == "langchain-ai/open_deep_research"
    assert reuse["user_facing_engine"] == "evidencegraph_deepresearch"
    assert any("deep_researcher.py" in item["path"] for item in reuse["copied_sources"])


def test_report_uses_llm_to_generate_actionable_research(tmp_path):
    llm = FakeResearchLLM()
    run = EvidenceGraphPipeline(runs_dir=tmp_path, llm=llm, require_llm=True).run(
        query="研究当前计算机就业情况",
        retriever="demo",
        max_sources=4,
    )
    report = Path(run.output_paths["report"]).read_text(encoding="utf-8")

    assert len(llm.calls) == 5
    assert "## 核心结论" in report
    assert "## 证据表" in report
    assert "## 分歧与风险" in report
    assert "## 行动建议" in report
    assert "校招岗位更看重可验证项目" in report
    assert "不要只用宏观就业难下结论" in report


def test_pipeline_generates_storm_style_outline_report(tmp_path):
    llm = FakeResearchLLM()
    run = EvidenceGraphPipeline(runs_dir=tmp_path, llm=llm, require_llm=True).run(
        query="研究当前计算机就业情况",
        retriever="demo",
        max_sources=3,
    )
    storm_report = Path(run.output_paths["storm_report"]).read_text(encoding="utf-8")

    assert "## 章节大纲" in storm_report
    assert "## 正文" in storm_report
    assert "### 1." in storm_report
    assert "## 参考资料" in storm_report
    assert "[src-demo-001]" in storm_report
    assert "STORM-style" in storm_report


def test_eval_records_benchmark_judge_citation_trajectory_and_leakage(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    run = EvidenceGraphPipeline(runs_dir=tmp_path).run(
        query="研究当前计算机就业情况",
        retriever="demo",
        max_sources=4,
    )
    eval_result = json.loads(Path(run.output_paths["eval"]).read_text(encoding="utf-8"))

    assert eval_result["benchmark_reference"]["inspired_by"] == [
        "Alibaba-NLP/DeepResearch",
        "Deep Research Bench",
        "BrowseComp",
        "GAIA",
        "FRAMES",
        "GPT Researcher",
        "STORM",
        "Agent-Reach",
    ]
    assert eval_result["citation_eval"]["citation_coverage"] == 1.0
    assert eval_result["citation_eval"]["citation_accuracy_proxy"] > 0
    assert eval_result["judge_eval"]["rubric"]["coverage"] >= 0
    assert "missing_points" in eval_result["judge_eval"]
    assert eval_result["trajectory_eval"]["retriever"] == "demo"
    assert eval_result["trajectory_eval"]["tool_calls"] >= 1
    assert eval_result["trajectory_eval"]["llm_calls"] == 0
    assert eval_result["leakage_risk"]["risk_level"] in {"low", "medium", "high"}
    assert eval_result["source_quality"]["avg_source_quality"] > 0
    assert eval_result["source_quality"]["sources"][0]["tier"] in {"low", "medium", "high"}


def test_evidence_card_normalizes_string_confidence_from_llm(tmp_path):
    run = EvidenceGraphPipeline(runs_dir=tmp_path, llm=StringConfidenceLLM(), require_llm=True).run(
        query="研究当前计算机就业情况",
        retriever="demo",
        max_sources=2,
    )
    evidence = json.loads(Path(run.output_paths["evidence_cards"]).read_text(encoding="utf-8"))

    assert evidence[0]["confidence"] == 0.9


def test_pipeline_enriches_selected_sources_before_evidence_generation(tmp_path):
    llm = FakeResearchLLM()

    def page_reader(url: str) -> PageReadResult:
        return PageReadResult(
            "Official full page evidence " * 30,
            "jina_reader",
            "2026-07-11T00:00:00+00:00",
        )

    run = EvidenceGraphPipeline(
        runs_dir=tmp_path,
        llm=llm,
        require_llm=True,
        page_reader=page_reader,
    ).run(
        query="研究当前计算机就业情况",
        retriever="demo",
        max_sources=2,
    )

    sources = json.loads(Path(run.output_paths["sources"]).read_text(encoding="utf-8"))
    assert sources[0]["extraction_method"] == "jina_reader"
    assert sources[0]["content_hash"]
    assert sources[0]["content"].startswith("Official full page evidence")
    assert "has_extractable_content" in sources[0]["quality"]["reasons"]
    assert any("Official full page evidence" in prompt for prompt in llm.calls)


def test_pipeline_falls_back_to_search_snippet_when_page_reader_fails(tmp_path):
    def page_reader(url: str) -> PageReadResult:
        return PageReadResult("", "unavailable", "2026-07-11T00:00:00+00:00")

    run = EvidenceGraphPipeline(
        runs_dir=tmp_path,
        disable_llm=True,
        page_reader=page_reader,
    ).run(
        query="fallback",
        retriever="demo",
        max_sources=2,
    )

    sources = json.loads(Path(run.output_paths["sources"]).read_text(encoding="utf-8"))
    assert sources[0]["content"] == sources[0]["snippet"]
    assert sources[0]["extraction_method"] == "search_snippet"
    assert sources[0]["content_hash"]


def test_demo_pipeline_keeps_default_execution_offline(tmp_path, monkeypatch):
    calls = []

    def forbidden_reader(url: str) -> PageReadResult:
        calls.append(url)
        raise AssertionError("demo mode must not access the network")

    monkeypatch.setattr(pipeline_module, "read_page", forbidden_reader)
    run = EvidenceGraphPipeline(runs_dir=tmp_path, disable_llm=True).run(
        query="offline demo",
        retriever="demo",
        max_sources=2,
    )

    sources = json.loads(Path(run.output_paths["sources"]).read_text(encoding="utf-8"))
    assert calls == []
    assert sources[0]["extraction_method"] == "search_snippet"


def test_pipeline_injects_researcher_and_async_supervisor_through_main_graph(tmp_path, monkeypatch):
    calls = []
    compressed_context_calls = []

    class AsyncSupervisor:
        def invoke(self, state):
            raise AssertionError("the synchronous supervisor path must not be used")

        async def ainvoke(self, state):
            calls.append(("supervisor_ainvoke", state["research_brief"]["question"]))
            return {
                "research_units": [
                    ResearchUnit(unit_id="unit-real", topic="offline research", status="completed")
                ],
                "sources": [
                    {
                        "source_id": "src-runtime-001",
                        "title": "Runtime source",
                        "url": "https://example.test/runtime",
                        "snippet": "Research evidence from the runtime graph.",
                        "retriever": "demo",
                        "research_unit_ids": ["unit-real"],
                    }
                ],
            }

    researcher_graph = object()

    def fake_researcher_builder(model, tools):
        calls.append(("researcher_builder", model, tools))
        return researcher_graph

    def fake_supervisor_builder(model, received_researcher_graph):
        calls.append(("supervisor_builder", model, received_researcher_graph))
        return AsyncSupervisor()

    monkeypatch.setattr(pipeline_module, "build_researcher_graph", fake_researcher_builder)
    monkeypatch.setattr(pipeline_module, "build_supervisor_graph", fake_supervisor_builder)

    runtime_model = object()
    runtime_tools = RuntimeTools(
        retrieve=lambda query, retriever, max_sources: [],
        page_reader=lambda url: PageReadResult("Runtime body", "direct_html", "2026-07-12T00:00:00+00:00"),
        retriever="demo",
    )
    pipeline = EvidenceGraphPipeline(
        runs_dir=tmp_path,
        disable_llm=True,
        runtime_model=runtime_model,
        runtime_tools=runtime_tools,
    )
    monkeypatch.setattr(
        pipeline,
        "_compress_context",
        lambda sources: compressed_context_calls.append(sources) or {"from": "graph-state"},
    )

    run = pipeline.run("runtime facade", retriever="demo", max_sources=1)

    assert run.status == "completed"
    assert calls == [
        ("researcher_builder", runtime_model, runtime_tools),
        ("supervisor_builder", runtime_model, researcher_graph),
        ("supervisor_ainvoke", "runtime facade"),
    ]
    assert len(compressed_context_calls) == 1
    assert json.loads(Path(run.output_paths["compressed_context"]).read_text(encoding="utf-8")) == {
        "from": "graph-state"
    }
    research_units = json.loads(Path(run.output_paths["research_units"]).read_text(encoding="utf-8"))
    assert research_units[0]["unit_id"] == "unit-real"


def test_runtime_model_priority_respects_disable_llm_and_existing_llm(tmp_path, monkeypatch):
    remote_model = object()
    built_models = []
    monkeypatch.setenv("OPENAI_API_KEY", "host-key")
    monkeypatch.setenv("OPENAI_MODEL", "host-model")
    monkeypatch.setattr(
        pipeline_module,
        "build_chat_model",
        lambda settings: built_models.append(settings) or remote_model,
    )

    explicit_model = object()
    assert EvidenceGraphPipeline(
        runs_dir=tmp_path,
        runtime_model=explicit_model,
        disable_llm=True,
    )._runtime_model_for_graph() is explicit_model

    disabled_runtime = EvidenceGraphPipeline(
        runs_dir=tmp_path,
        disable_llm=True,
    )._runtime_model_for_graph()
    assert type(disabled_runtime).__name__ == "_OfflineRuntimeModel"

    class ToolCallingLLM:
        def bind_tools(self, schemas):
            return self

        async def ainvoke(self, messages):
            return None

    tool_calling_llm = ToolCallingLLM()
    assert EvidenceGraphPipeline(
        runs_dir=tmp_path,
        llm=tool_calling_llm,
    )._runtime_model_for_graph() is tool_calling_llm

    legacy_llm = FakeResearchLLM()
    legacy_runtime = EvidenceGraphPipeline(
        runs_dir=tmp_path,
        llm=legacy_llm,
    )._runtime_model_for_graph()
    assert type(legacy_runtime).__name__ == "_OfflineRuntimeModel"

    assert EvidenceGraphPipeline(runs_dir=tmp_path)._runtime_model_for_graph() is remote_model
    assert len(built_models) == 1


def test_explicit_complete_only_openai_llm_ignores_host_runtime_credentials(tmp_path, monkeypatch):
    build_calls = []
    monkeypatch.setenv("OPENAI_API_KEY", "host-key")
    monkeypatch.setenv("OPENAI_MODEL", "host-model")
    monkeypatch.setattr(
        pipeline_module,
        "build_chat_model",
        lambda settings: build_calls.append(settings),
    )

    runtime = EvidenceGraphPipeline(
        runs_dir=tmp_path,
        llm=pipeline_module.OpenAICompatibleLLM(
            api_key="caller-key",
            model="caller-model",
        ),
    )._runtime_model_for_graph()

    assert type(runtime).__name__ == "_OfflineRuntimeModel"
    assert build_calls == []


def test_runtime_factory_falls_back_when_signature_is_unavailable(monkeypatch):
    calls = []

    class CallableFactory:
        def __call__(self, value):
            calls.append(value)
            return "built"

    factory = CallableFactory()

    original_signature = pipeline_module.inspect.signature
    monkeypatch.setattr(
        pipeline_module.inspect,
        "signature",
        lambda candidate: (
            (_ for _ in ()).throw(ValueError("signature unavailable"))
            if candidate is factory
            else original_signature(candidate)
        ),
    )

    result = pipeline_module._build_runtime_component(
        factory,
        "value",
        trace_event=lambda **event: None,
    )

    assert result == "built"
    assert calls == ["value"]


def test_runtime_factory_does_not_keyword_inject_positional_only_trace_callback():
    callback = lambda **event: None

    def factory(value, trace_event=None, /):
        return value, trace_event

    result = pipeline_module._build_runtime_component(
        factory,
        "value",
        trace_event=callback,
    )

    assert result == ("value", None)


def test_runtime_factory_injects_trace_into_bound_callable_with_kwargs():
    callback = lambda **event: None

    class Factory:
        def build(self, value, **kwargs):
            return value, kwargs

    result = pipeline_module._build_runtime_component(
        Factory().build,
        "value",
        trace_event=callback,
    )

    assert result == ("value", {"trace_event": callback})


def test_runtime_factory_injects_multiple_supported_optional_kwargs():
    trace_callback = lambda **event: None
    cancel_callback = lambda run_id: True

    def factory(value, *, trace_event, cancel_requested):
        return value, trace_event, cancel_requested

    result = pipeline_module._build_runtime_component(
        factory,
        "value",
        trace_event=trace_callback,
        cancel_requested=cancel_callback,
    )

    assert result == ("value", trace_callback, cancel_callback)


def test_runtime_factory_only_injects_optional_kwargs_supported_by_custom_factory():
    trace_callback = lambda **event: None

    def factory(value, *, trace_event):
        return value, trace_event

    result = pipeline_module._build_runtime_component(
        factory,
        "value",
        trace_event=trace_callback,
        cancel_requested=lambda run_id: True,
    )

    assert result == ("value", trace_callback)


def test_pipeline_wires_control_cancellation_into_production_researcher(tmp_path):
    run = EvidenceGraphPipeline(runs_dir=tmp_path).create_run_record(
        "production cancellation wiring",
        retriever="demo",
        max_sources=1,
    )
    control_store = RunControlStore(run.output_paths["control"])
    retrieval_calls = []

    class CancellingModel:
        def __init__(self):
            self.invocations = 0

        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            self.invocations += 1
            if self.invocations == 1:
                control_store.request_cancel()
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_web",
                            "args": {"query": "cancel boundary", "max_results": 1},
                            "id": "search-after-cancel",
                            "type": "tool_call",
                        }
                    ],
                )
            return AIMessage(content="Cancelled before tool execution.")

    pipeline = EvidenceGraphPipeline(
        runs_dir=tmp_path,
        runtime_model=CancellingModel(),
        runtime_tools=RuntimeTools(
            retrieve=lambda query, retriever, max_sources: retrieval_calls.append(query) or [],
            page_reader=lambda url: None,
        ),
        supervisor_factory=lambda model, researcher_graph: researcher_graph,
    )
    dependencies = pipeline._runtime_dependencies(
        run,
        pipeline_module.TraceWriter(run.output_paths["trace"]),
        {},
    )

    result = asyncio.run(
        dependencies.supervisor_graph.ainvoke(
            {
                "run_id": run.run_id,
                "unit": ResearchUnit(
                    unit_id="unit-production-cancel",
                    topic="cancel boundary",
                    status="planned",
                ),
                "researcher_messages": [],
                "sources": [],
                "raw_notes": [],
                "tool_call_iterations": 0,
                "budget": ResearchBudget(max_tool_calls_per_researcher=2),
            }
        )
    )

    cancellation_messages = [
        message
        for message in result["researcher_messages"]
        if isinstance(message, ToolMessage)
    ]
    assert retrieval_calls == []
    assert len(cancellation_messages) == 1
    assert cancellation_messages[0].tool_call_id == "search-after-cancel"


def test_pipeline_pauses_and_resumes_from_sqlite_checkpoint(tmp_path):
    pipeline = EvidenceGraphPipeline(runs_dir=tmp_path, disable_llm=True)
    run = pipeline.create_run_record("pause and resume", retriever="demo", max_sources=1)
    RunControlStore(run.output_paths["control"]).request_pause()

    paused = pipeline.run_existing(run)

    assert paused.status == "paused"
    assert Path(paused.output_paths["checkpoint"]).exists()
    assert not Path(paused.output_paths["report"]).exists()

    resumed = pipeline.resume_existing(run.run_id)

    assert resumed.status == "completed"
    assert RunControlStore(resumed.output_paths["control"]).read().pause_requested is False
    assert Path(resumed.output_paths["report"]).exists()


def test_direct_resume_atomically_claims_and_clears_old_pause(tmp_path):
    pipeline = EvidenceGraphPipeline(runs_dir=tmp_path, disable_llm=True)
    run = pipeline.create_run_record("direct resume claim", retriever="demo", max_sources=1)
    run = pipeline.store.update_status(run, "paused")
    RunControlStore(run.output_paths["control"]).request_pause()
    observed = []
    pipeline._execute_existing = lambda claimed, *, resume: (
        observed.append(
            (
                claimed.status,
                RunControlStore(claimed.output_paths["control"]).read().pause_requested,
            )
        )
        or claimed
    )

    resumed = pipeline.resume_existing(run.run_id)

    assert resumed.status == "resume_requested"
    assert observed == [("resume_requested", False)]


def test_owned_worker_does_not_overwrite_new_pause_status_with_running(tmp_path):
    pipeline = EvidenceGraphPipeline(runs_dir=tmp_path, disable_llm=True)
    run = pipeline.create_run_record("owned worker", retriever="demo", max_sources=1)
    run = pipeline.store.update_status(run, "resume_requested")
    run = pipeline.store.update_status(run, "pause_requested")
    observed = []
    pipeline._runtime_dependencies = lambda *args: None

    def fake_invoke_graph(current, *args, **kwargs):
        observed.append(pipeline.store.get(current.run_id).status)
        return {"status": "paused"}, SimpleNamespace(interrupts=[object()])

    pipeline._invoke_graph = fake_invoke_graph

    result = pipeline._execute_existing(run, resume=True)

    assert observed == ["pause_requested"]
    assert result.status == "paused"


def test_owned_worker_consumes_cancel_after_interrupt_without_overwriting_status(tmp_path):
    pipeline = EvidenceGraphPipeline(runs_dir=tmp_path, disable_llm=True)
    run = pipeline.create_run_record("owned cancel worker", retriever="demo", max_sources=1)
    run = pipeline.store.update_status(run, "resume_requested")
    run = pipeline.store.update_status(run, "cancel_requested")
    observed = []
    invocations = 0
    pipeline._runtime_dependencies = lambda *args: None

    def fake_invoke_graph(current, *args, **kwargs):
        nonlocal invocations
        invocations += 1
        observed.append(pipeline.store.get(current.run_id).status)
        if invocations == 1:
            return {"status": "running"}, SimpleNamespace(interrupts=[object()])
        return {"status": "cancelled"}, SimpleNamespace(interrupts=[])

    pipeline._invoke_graph = fake_invoke_graph

    result = pipeline._execute_existing(run, resume=True)

    assert observed == ["cancel_requested", "cancel_requested"]
    assert result.status == "cancelled"


def test_cancel_wins_after_interrupt_before_paused_commit_and_current_worker_finishes(
    tmp_path,
    monkeypatch,
):
    pipeline = EvidenceGraphPipeline(runs_dir=tmp_path, disable_llm=True)
    run = pipeline.create_run_record("pause cancel race", retriever="demo", max_sources=1)
    control_store = RunControlStore(run.output_paths["control"])
    control_store.request_pause()
    original_update_status = pipeline.store.update_status
    original_transition_status = pipeline.store.transition_status
    injected = False

    def inject_cancel_once():
        nonlocal injected
        if injected:
            return
        injected = True
        control_store.request_cancel()
        original_transition_status(
            run.run_id,
            "cancel_requested",
            from_statuses={"running", "pause_requested", "resume_requested"},
        )

    def racing_update_status(current, status):
        if status == "paused":
            inject_cancel_once()
        return original_update_status(current, status)

    def racing_transition_status(run_id, status, *, from_statuses):
        if status == "paused":
            inject_cancel_once()
        return original_transition_status(
            run_id,
            status,
            from_statuses=from_statuses,
        )

    monkeypatch.setattr(pipeline.store, "update_status", racing_update_status)
    monkeypatch.setattr(pipeline.store, "transition_status", racing_transition_status)

    result = pipeline.run_existing(run)

    assert injected is True
    assert result.status == "cancelled"
    assert pipeline.store.get(run.run_id).status == "cancelled"
    assert control_store.read().cancel_requested is True


def test_cancel_wins_before_completed_terminal_commit(tmp_path, monkeypatch):
    pipeline = EvidenceGraphPipeline(runs_dir=tmp_path, disable_llm=True)
    run = pipeline.create_run_record("completed cancel race", retriever="demo", max_sources=1)
    control_store = RunControlStore(run.output_paths["control"])
    original_transition_status = pipeline.store.transition_status
    injected = False
    pipeline._runtime_dependencies = lambda *args: None
    pipeline._invoke_graph = lambda *args, **kwargs: (
        {"status": "completed"},
        SimpleNamespace(interrupts=[]),
    )

    def racing_transition_status(run_id, status, *, from_statuses):
        nonlocal injected
        if status == "completed" and not injected:
            injected = True
            control_store.request_cancel()
            original_transition_status(
                run_id,
                "cancel_requested",
                from_statuses={"running", "pause_requested", "resume_requested"},
            )
        return original_transition_status(
            run_id,
            status,
            from_statuses=from_statuses,
        )

    monkeypatch.setattr(pipeline.store, "transition_status", racing_transition_status)

    result = pipeline.run_existing(run)

    assert injected is True
    assert result.status == "cancelled"
    assert pipeline.store.get(run.run_id).status == "cancelled"


def test_cancel_wins_before_failed_terminal_commit_and_error_is_traced(tmp_path):
    pipeline = EvidenceGraphPipeline(runs_dir=tmp_path, disable_llm=True)
    run = pipeline.create_run_record("failed cancel race", retriever="demo", max_sources=1)
    control_store = RunControlStore(run.output_paths["control"])
    pipeline._runtime_dependencies = lambda *args: None

    def fail_after_cancel(current, *args, **kwargs):
        control_store.request_cancel()
        pipeline.store.transition_status(
            current.run_id,
            "cancel_requested",
            from_statuses={"running", "pause_requested", "resume_requested"},
        )
        raise RuntimeError("late worker failure")

    pipeline._invoke_graph = fail_after_cancel

    result = pipeline.run_existing(run)

    assert result.status == "cancelled"
    assert pipeline.store.get(run.run_id).status == "cancelled"
    terminal = read_trace(run.output_paths["trace"])[-1]
    assert terminal["event_type"] == "run_cancelled"
    assert terminal["status"] == "cancelled"
    assert terminal["payload"]["error"] == "late worker failure"


def test_exception_returns_existing_cancelled_terminal_without_overwriting_it(tmp_path):
    pipeline = EvidenceGraphPipeline(runs_dir=tmp_path, disable_llm=True)
    run = pipeline.create_run_record("existing cancelled race", retriever="demo", max_sources=1)
    pipeline._runtime_dependencies = lambda *args: None

    def fail_after_cancelled(current, *args, **kwargs):
        pipeline.store.transition_status(
            current.run_id,
            "cancelled",
            from_statuses={"running"},
        )
        raise RuntimeError("error after cancelled")

    pipeline._invoke_graph = fail_after_cancelled

    result = pipeline.run_existing(run)

    assert result.status == "cancelled"
    terminal = read_trace(run.output_paths["trace"])[-1]
    assert terminal["event_type"] == "run_cancelled"
    assert terminal["payload"]["error"] == "error after cancelled"


def test_run_existing_merges_runtime_paths_without_overwriting_newer_disk_status(tmp_path):
    pipeline = EvidenceGraphPipeline(runs_dir=tmp_path, disable_llm=True)
    original = pipeline.create_run_record("stale startup", retriever="demo", max_sources=1)
    current = pipeline.store.update_status(original, "pause_requested")
    stale_paths = {
        key: value
        for key, value in original.output_paths.items()
        if key not in {"checkpoint", "control", "research_units"}
    }
    stale = original.model_copy(update={"status": "created", "output_paths": stale_paths})
    pipeline._execute_existing = lambda run, *, resume: run

    merged = pipeline.run_existing(stale)

    assert merged.status == current.status == "pause_requested"
    assert {"checkpoint", "control", "research_units"} <= merged.output_paths.keys()
    assert pipeline.store.get(original.run_id).status == "pause_requested"


def test_prepare_missing_control_does_not_rewrite_newer_status_after_path_lock(
    tmp_path,
    monkeypatch,
):
    pipeline = EvidenceGraphPipeline(runs_dir=tmp_path, disable_llm=True)
    run = pipeline.create_run_record("control initialization race", retriever="demo", max_sources=1)
    Path(run.output_paths["control"]).unlink()
    original_ensure_output_paths = pipeline.store.ensure_output_paths

    def racing_ensure_output_paths(run_id, output_paths):
        prepared = original_ensure_output_paths(run_id, output_paths)
        newer = prepared.model_copy(update={"status": "cancel_requested"})
        Path(prepared.output_paths["state"]).write_text(
            newer.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return prepared

    monkeypatch.setattr(
        pipeline.store,
        "ensure_output_paths",
        racing_ensure_output_paths,
    )

    pipeline.prepare_existing_runtime_paths(run.run_id)

    assert Path(run.output_paths["control"]).exists()
    assert pipeline.store.get(run.run_id).status == "cancel_requested"


def test_pipeline_cancel_command_finishes_without_report(tmp_path):
    pipeline = EvidenceGraphPipeline(runs_dir=tmp_path, disable_llm=True)
    run = pipeline.create_run_record("cancel", retriever="demo", max_sources=1)
    RunControlStore(run.output_paths["control"]).request_cancel()

    cancelled = pipeline.run_existing(run)

    assert cancelled.status == "cancelled"
    assert not Path(cancelled.output_paths["report"]).exists()


def test_pipeline_resumes_failed_node_without_repeating_completed_nodes(tmp_path):
    class FailsOncePipeline(EvidenceGraphPipeline):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.call_counts = {"brief": 0, "evidence": 0}

        def _runtime_dependencies(self, run, trace, workflow_holder):
            dependencies = super()._runtime_dependencies(run, trace, workflow_holder)
            research_brief = dependencies.research_brief
            build_evidence = dependencies.build_evidence

            def counted_brief(state):
                self.call_counts["brief"] += 1
                return research_brief(state)

            def fails_once(state):
                self.call_counts["evidence"] += 1
                if self.call_counts["evidence"] == 1:
                    raise RuntimeError("fail evidence once")
                return build_evidence(state)

            return replace(
                dependencies,
                research_brief=counted_brief,
                build_evidence=fails_once,
            )

    pipeline = FailsOncePipeline(runs_dir=tmp_path, disable_llm=True)
    run = pipeline.create_run_record("failure resume", retriever="demo", max_sources=1)

    with pytest.raises(RuntimeError, match="fail evidence once"):
        pipeline.run_existing(run)

    resumed = pipeline.resume_existing(run.run_id)

    assert resumed.status == "completed"
    assert pipeline.call_counts == {"brief": 1, "evidence": 2}
