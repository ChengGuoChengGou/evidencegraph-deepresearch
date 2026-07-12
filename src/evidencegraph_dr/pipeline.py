from __future__ import annotations

import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from evidencegraph_dr.eval import basic_metrics, build_eval_result
from evidencegraph_dr.llm import OpenAICompatibleLLM, ResearchLLM, parse_json_object
from evidencegraph_dr.models import EvidenceCard, ResearchRun, TraceEvent, create_run, utc_now
from evidencegraph_dr.retriever import retrieve_sources
from evidencegraph_dr.runtime.checkpoint import checkpoint_context, graph_config
from evidencegraph_dr.runtime.config import ResearchBudget
from evidencegraph_dr.runtime.control import RunControlStore
from evidencegraph_dr.runtime.graph import RuntimeDependencies, build_research_graph
from evidencegraph_dr.runtime.model import ModelSettings, build_chat_model
from evidencegraph_dr.runtime.researcher import build_researcher_graph
from evidencegraph_dr.runtime.supervisor import build_supervisor_graph
from evidencegraph_dr.runtime.tools import RuntimeTools
from evidencegraph_dr.source_identity import content_hash, merge_sources
from evidencegraph_dr.source_quality import annotate_sources, score_sources, select_sources
from evidencegraph_dr.storage import RunStore, TraceWriter, write_json
from evidencegraph_dr.web_extract import PageReadResult, read_page
from evidencegraph_dr.workflow import describe_workflow


class EvidenceGraphPipeline:
    """Open Deep Research style pipeline backed by real search and LLM synthesis."""

    def __init__(
        self,
        runs_dir: Path,
        project_root: Path | None = None,
        llm: ResearchLLM | None = None,
        require_llm: bool = False,
        disable_llm: bool = False,
        page_reader: Callable[[str], PageReadResult] | None = None,
        runtime_model: Any | None = None,
        runtime_tools: RuntimeTools | None = None,
        researcher_factory: Callable[[Any, RuntimeTools], Any] | None = None,
        supervisor_factory: Callable[[Any, Any], Any] | None = None,
    ):
        self.runs_dir = runs_dir
        self.project_root = project_root or Path(__file__).resolve().parents[2]
        self.store = RunStore(runs_dir)
        self._llm_was_explicit = llm is not None
        self.llm = llm if llm is not None else OpenAICompatibleLLM()
        self.require_llm = require_llm
        self.disable_llm = disable_llm
        self.page_reader_is_default = page_reader is None
        self.page_reader = page_reader or read_page
        self.runtime_model = runtime_model
        self.runtime_tools = runtime_tools
        self.researcher_factory = researcher_factory or build_researcher_graph
        self.supervisor_factory = supervisor_factory or build_supervisor_graph
        self.llm_calls = 0

    def run(self, query: str, retriever: str = "agent_reach", max_sources: int = 5) -> ResearchRun:
        run = create_run(runs_dir=self.runs_dir, query=query, retriever=retriever, max_sources=max_sources)
        self.store.save(run)
        return self.run_existing(run)

    def create_run_record(self, query: str, retriever: str = "agent_reach", max_sources: int = 5) -> ResearchRun:
        run = create_run(runs_dir=self.runs_dir, query=query, retriever=retriever, max_sources=max_sources)
        return self.store.save(run)

    def run_existing(self, run: ResearchRun) -> ResearchRun:
        """Run the existing public pipeline API through the main LangGraph."""
        run = self.prepare_existing_runtime_paths(run.run_id)
        return self._execute_existing(run, resume=False)

    def resume_existing(self, run_id: str, *, preclaimed: bool = False) -> ResearchRun:
        prepared = self.prepare_existing_runtime_paths(run_id)
        if preclaimed:
            run = prepared
        else:
            run, claimed, _ = self.store.claim_resume(
                run_id,
                output_paths=prepared.output_paths,
            )
            if not claimed:
                return run
        return self._execute_existing(run, resume=True)

    def prepare_existing_runtime_paths(self, run_id: str) -> ResearchRun:
        candidate = self._with_runtime_paths(self.store.get(run_id))
        return self.store.ensure_output_paths(run_id, candidate.output_paths)

    def _execute_existing(self, run: ResearchRun, *, resume: bool) -> ResearchRun:
        trace = TraceWriter(run.output_paths["trace"])
        event_type = "run_resumed" if resume else "run_started"
        self._event(trace, run, "run", event_type, "研究任务已创建。", {"query": run.query, "retriever": run.retriever})
        run, _, _ = self.store.transition_status(
            run.run_id,
            "running",
            from_statuses={"resume_requested"} if resume else {"created"},
        )

        try:
            workflow_holder: dict[str, dict[str, Any]] = {}
            dependencies = self._runtime_dependencies(run, trace, workflow_holder)
            graph_resume = resume
            while True:
                state, checkpoint = self._invoke_graph(
                    run,
                    dependencies,
                    workflow_holder,
                    trace,
                    resume=graph_resume,
                )
                if not checkpoint.interrupts:
                    break

                run, paused_claimed, current_status = self.store.transition_status(
                    run.run_id,
                    "paused",
                    from_statuses={"running", "pause_requested", "resume_requested"},
                )
                if paused_claimed:
                    self._event(trace, run, "run", "run_paused", "pause_requested")
                    return run
                if current_status == "cancel_requested":
                    graph_resume = True
                    continue
                return run

            run = self._commit_terminal_status(run.run_id, state["status"])
            if run.status == "completed":
                self._event(trace, run, "report", "storm_report_written", "已生成 STORM-style 结构化章节报告。")
                self._event(trace, run, "run", "run_completed", "研究任务已完成。", {"llm_calls": self.llm_calls})
            elif run.status == "cancelled":
                self._event(trace, run, "run", "run_cancelled", "cancel_requested")
            return run
        except Exception as exc:
            run, failed_claimed, current_status = self.store.transition_status(
                run.run_id,
                "failed",
                from_statuses={"running", "pause_requested", "resume_requested"},
            )
            if failed_claimed:
                self._event(
                    trace,
                    run,
                    "run",
                    "run_failed",
                    str(exc),
                    {"error": str(exc)},
                    status="failed",
                )
            elif current_status == "cancel_requested":
                run, _, _ = self.store.transition_status(
                    run.run_id,
                    "cancelled",
                    from_statuses={"cancel_requested"},
                )
            if run.status == "cancelled":
                self._event(
                    trace,
                    run,
                    "run",
                    "run_cancelled",
                    "cancel_requested",
                    {"error": str(exc), "worker_outcome": "failed"},
                    status="cancelled",
                )
                return run
            raise

    def _invoke_graph(
        self,
        run: ResearchRun,
        dependencies: RuntimeDependencies,
        workflow_holder: dict[str, dict[str, Any]],
        trace: TraceWriter,
        *,
        resume: bool,
    ) -> tuple[dict[str, Any], Any]:
        config = graph_config(run.run_id)
        with checkpoint_context(run.output_paths["checkpoint"]) as checkpointer:
            graph = build_research_graph(
                dependencies,
                dependencies.supervisor_graph,
                checkpointer=checkpointer,
            )
            workflow_holder["value"] = describe_workflow(graph, self.project_root)
            self._event(trace, run, "workflow", "langgraph_compiled", "已编译 Open Deep Research 风格 LangGraph 状态流。")
            if resume:
                checkpoint = graph.get_state(config)
                graph_input = (
                    Command(resume={"action": "continue"})
                    if checkpoint.interrupts
                    else None
                )
            else:
                graph_input = {
                    "run_id": run.run_id,
                    "query": run.query,
                    "retriever": run.retriever,
                    "max_sources": run.max_sources,
                    "budget": ResearchBudget(max_selected_sources=run.max_sources),
                    "status": run.status,
                }
            state = graph.invoke(graph_input, config)
            checkpoint = graph.get_state(config)
        return state, checkpoint

    def _runtime_dependencies(
        self,
        run: ResearchRun,
        trace: TraceWriter,
        workflow_holder: dict[str, dict[str, Any]],
    ) -> RuntimeDependencies:
        runtime_model = self._runtime_model_for_graph()
        runtime_tools = self.runtime_tools or RuntimeTools(
            page_reader=self.page_reader,
            retriever=run.retriever,
        )

        def trace_runtime(**event: Any) -> None:
            self._event(
                trace,
                run,
                event.pop("phase"),
                event.pop("event_type"),
                event.pop("message"),
                event.pop("payload", {}),
                **event,
            )

        control_store = RunControlStore(run.output_paths["control"])
        researcher_graph = _build_runtime_component(
            self.researcher_factory,
            runtime_model,
            runtime_tools,
            trace_event=trace_runtime,
            cancel_requested=lambda requested_run_id: (
                requested_run_id == run.run_id
                and control_store.read().cancel_requested
            ),
        )
        supervisor_graph = _build_runtime_component(
            self.supervisor_factory,
            runtime_model,
            researcher_graph,
            trace_event=trace_runtime,
        )
        def research_brief(state: dict[str, Any]) -> dict[str, Any]:
            self._event(trace, run, "llm", "research_brief_started", "正在调用 LLM 生成研究计划。")
            brief = self._research_brief(state["query"])
            self._event(trace, run, "plan", "research_brief_written", "已生成研究计划。", {"search_queries": brief.get("search_queries", [])})
            return {"research_brief": brief}

        def build_evidence(state: dict[str, Any]) -> dict[str, Any]:
            sources, source_quality = select_sources(
                state.get("sources", []), max_sources=state["max_sources"]
            )
            selection_metadata = {
                key: source_quality[key]
                for key in (
                    "discarded_sources",
                    "deduplicated_count",
                    "candidate_count",
                    "selected_count",
                    "min_score",
                )
            }
            sources = annotate_sources(self._enrich_sources(sources))
            source_quality = score_sources(sources)
            source_quality.update(selection_metadata)
            self._event(
                trace,
                run,
                "retrieve",
                "source_quality_scored",
                f"已完成来源质量门控，选择 {len(sources)} 条，去重 {source_quality['deduplicated_count']} 条，低质量剔除 {len(source_quality['discarded_sources'])} 条。",
                {
                    "avg_source_quality": source_quality["avg_source_quality"],
                    "selected_count": len(sources),
                    "deduplicated_count": source_quality["deduplicated_count"],
                    "discarded_count": len(source_quality["discarded_sources"]),
                },
            )
            compressed_context = self._compress_context(sources)
            self._event(trace, run, "compress", "context_compressed", "已压缩网页正文和搜索摘要。")
            self._event(trace, run, "llm", "evidence_cards_started", "正在调用 LLM 抽取证据卡片。")
            evidence = self._evidence_cards(state["query"], sources)
            self._event(trace, run, "evidence", "evidence_cards_written", f"已抽取 {len(evidence)} 张证据卡片。", {"evidence_count": len(evidence)})
            return {
                "prepared_sources": sources,
                "compressed_context": compressed_context,
                "evidence_cards": [card.model_dump() for card in evidence],
            }

        def build_claim_graph(state: dict[str, Any]) -> dict[str, Any]:
            evidence = [EvidenceCard.model_validate(card) for card in state.get("evidence_cards", [])]
            claim_graph = self._claim_graph(state["query"], evidence)
            self._event(trace, run, "evidence", "claim_graph_built", "已构建 Claim Graph。", {"node_count": len(claim_graph["nodes"]), "edge_count": len(claim_graph["edges"])})
            return {"claim_graph": claim_graph}

        def build_report(state: dict[str, Any]) -> dict[str, Any]:
            evidence = [EvidenceCard.model_validate(card) for card in state.get("evidence_cards", [])]
            self._event(trace, run, "llm", "report_started", "正在调用 LLM 生成标准 Deep Research 报告。")
            sources = state.get("prepared_sources", state.get("sources", []))
            preliminary_eval = basic_metrics(evidence, state["claim_graph"], sources)
            report = self._report(state["query"], state["research_brief"], sources, evidence, state["claim_graph"], preliminary_eval)
            self._event(trace, run, "report", "final_report_written", "已生成带引用的最终研究报告。")
            return {"report": report}

        def build_eval(state: dict[str, Any]) -> dict[str, Any]:
            evidence = [EvidenceCard.model_validate(card) for card in state.get("evidence_cards", [])]
            self._event(trace, run, "llm", "judge_started", "正在调用 LLM-as-Judge 评估报告。")
            sources = state.get("prepared_sources", state.get("sources", []))
            judge_eval = self._judge_report(state["query"], state["report"], evidence, sources)
            eval_result = build_eval_result(query=state["query"], retriever=state["retriever"], research_brief=state["research_brief"], sources=sources, evidence=evidence, claim_graph=state["claim_graph"], report=state["report"], llm_calls=self.llm_calls, judge_eval=judge_eval)
            self._event(trace, run, "eval", "judge_eval_written", "已完成 LLM-as-Judge 测评。", {"llm_calls": self.llm_calls})
            self._event(trace, run, "llm", "storm_report_started", "正在调用 LLM 生成 STORM-style 结构化章节报告。")
            return {"eval_result": eval_result}

        def write_artifacts(state: dict[str, Any]) -> dict[str, Any]:
            write_json(run.output_paths["workflow"], workflow_holder["value"])
            write_json(run.output_paths["research_brief"], state["research_brief"])
            sources = state.get("prepared_sources", state.get("sources", []))
            write_json(run.output_paths["sources"], sources)
            write_json(run.output_paths["compressed_context"], state["compressed_context"])
            write_json(run.output_paths["evidence_cards"], state.get("evidence_cards", []))
            write_json(run.output_paths["claim_graph"], state["claim_graph"])
            write_json(run.output_paths["eval"], state["eval_result"])
            write_json(run.output_paths["reuse_map"], self._reuse_map(workflow_holder["value"]))
            write_json(run.output_paths["research_units"], [unit.model_dump() if hasattr(unit, "model_dump") else unit for unit in state.get("research_units", [])])
            Path(run.output_paths["report"]).write_text(state["report"], encoding="utf-8")
            evidence = [EvidenceCard.model_validate(card) for card in state.get("evidence_cards", [])]
            storm_report = self._storm_report(state["query"], state["research_brief"], sources, evidence, state["eval_result"])
            Path(run.output_paths["storm_report"]).write_text(storm_report, encoding="utf-8")
            return {}

        return RuntimeDependencies(
            research_brief=research_brief,
            supervisor_graph=supervisor_graph,
            build_evidence=build_evidence,
            build_claim_graph=build_claim_graph,
            build_report=build_report,
            build_eval=build_eval,
            write_artifacts=write_artifacts,
            trace_event=lambda _state, event_type, **payload: self._event(
                trace,
                run,
                "runtime",
                event_type,
                event_type,
                payload,
            ),
            check_control=lambda _state: control_store.read(),
        )

    def _runtime_model_for_graph(self) -> Any:
        if self.runtime_model is not None:
            return self.runtime_model

        if self.disable_llm:
            return _OfflineRuntimeModel()

        if _supports_runtime_model(self.llm):
            return self.llm

        if self._llm_was_explicit:
            return _OfflineRuntimeModel()

        if not isinstance(self.llm, OpenAICompatibleLLM):
            return _OfflineRuntimeModel()

        settings = ModelSettings.from_env()
        if settings.api_key and settings.model:
            return build_chat_model(settings)
        return _OfflineRuntimeModel()

    @staticmethod
    def _with_runtime_paths(run: ResearchRun) -> ResearchRun:
        if all(
            name in run.output_paths for name in ("checkpoint", "control", "research_units")
        ):
            return run
        output_paths = dict(run.output_paths)
        run_dir = Path(output_paths["state"]).parent
        output_paths.setdefault("checkpoint", str(run_dir / "checkpoint.sqlite"))
        output_paths.setdefault("control", str(run_dir / "control.json"))
        output_paths.setdefault("research_units", str(run_dir / "research_units.json"))
        return run.model_copy(update={"output_paths": output_paths})

    def _commit_terminal_status(self, run_id: str, status: str) -> ResearchRun:
        active_statuses = {"running", "pause_requested", "resume_requested"}
        from_statuses = active_statuses | (
            {"cancel_requested"} if status == "cancelled" else set()
        )
        run, claimed, current_status = self.store.transition_status(
            run_id,
            status,
            from_statuses=from_statuses,
        )
        if claimed or current_status != "cancel_requested":
            return run
        run, _, _ = self.store.transition_status(
            run_id,
            "cancelled",
            from_statuses={"cancel_requested"},
        )
        return run

    def _research_brief(self, query: str) -> dict[str, Any]:
        if self._can_use_llm():
            text = self._complete(
                [
                    {"role": "system", "content": "你是 Deep Research 研究规划 Agent。只输出 JSON。"},
                    {
                        "role": "user",
                        "content": (
                            "为下面问题生成研究计划，JSON 字段：question, sub_questions, search_queries, method。"
                            f"\n问题：{query}"
                        ),
                    },
                ],
                temperature=0.1,
            )
            return parse_json_object(text)

        self._ensure_llm_optional()
        return {
            "question": query,
            "sub_questions": [
                f"{query} 的背景和现状是什么？",
                f"{query} 的关键证据和分歧在哪里？",
                f"{query} 对个人决策有什么影响？",
            ],
            "search_queries": [query, f"{query} 最新趋势", f"{query} 风险 机会"],
            "method": "clarify -> retrieve -> extract evidence -> claim graph -> cited report",
        }

    def _retrieve_candidates(
        self,
        query: str,
        research_brief: dict[str, Any],
        retriever: str,
        max_sources: int,
    ) -> list[dict[str, str]]:
        search_queries = [str(item).strip() for item in research_brief.get("search_queries", []) if str(item).strip()]
        if query not in search_queries:
            search_queries.insert(0, query)
        search_queries = search_queries[:3]
        per_query = max(1, min(max_sources, 4))
        candidates: list[dict[str, str]] = []
        for query_index, search_query in enumerate(search_queries, start=1):
            for source in retrieve_sources(search_query, retriever, per_query):
                enriched = dict(source)
                enriched["search_query"] = search_query
                enriched["retrieval_round"] = str(query_index)
                candidates.append(enriched)
        return merge_sources(candidates)

    def _enrich_sources(self, sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
        enriched_sources = []
        for source in sources:
            enriched = dict(source)
            if self.page_reader_is_default and source.get("retriever") == "demo":
                result = PageReadResult("", "unavailable", utc_now())
            else:
                result = self.page_reader(str(source.get("url", "")))
            content = result.content.strip()
            method = result.extraction_method
            if not content:
                content = str(source.get("snippet", "")).strip()
                method = "search_snippet"
            enriched["content"] = content
            enriched["content_hash"] = content_hash(content)
            enriched["extraction_method"] = method
            enriched["fetched_at"] = result.fetched_at
            enriched_sources.append(enriched)
        return enriched_sources

    @staticmethod
    def _compress_context(sources: list[dict[str, str]]) -> dict[str, Any]:
        summaries = [
            {
                "source_id": source["source_id"],
                "title": source["title"],
                "url": source["url"],
                "text": (source.get("content") or source.get("snippet") or "")[:1800],
            }
            for source in sources
        ]
        return {
            "source_count": len(sources),
            "source_ids": [source["source_id"] for source in sources],
            "summaries": summaries,
        }

    def _evidence_cards(self, query: str, sources: list[dict[str, str]]) -> list[EvidenceCard]:
        if self._can_use_llm():
            text = self._complete(
                [
                    {"role": "system", "content": "你是证据抽取 Agent。只输出 JSON。"},
                    {
                        "role": "user",
                        "content": (
                            "基于来源为研究问题抽取 4-8 张证据卡片。"
                            "JSON 字段：cards，每项包含 evidence_id, source_url, title, claim, quote, confidence。"
                            "quote 必须来自来源文本或忠实压缩来源摘要。"
                            f"\n问题：{query}\n来源：\n{_sources_for_prompt(sources)}"
                        ),
                    },
                ],
                temperature=0.1,
            )
            payload = parse_json_object(text)
            return [EvidenceCard.model_validate(_normalize_evidence_card(card)) for card in payload.get("cards", [])]

        self._ensure_llm_optional()
        return [
            EvidenceCard(
                evidence_id=source["source_id"].replace("src", "ev"),
                source_url=source["url"],
                title=source["title"],
                claim=source["snippet"],
                quote=(source.get("content") or source["snippet"])[:500],
                confidence=0.78,
            )
            for source in sources
        ]

    @staticmethod
    def _claim_graph(query: str, evidence: list[EvidenceCard]) -> dict[str, Any]:
        claim_id = "claim-main"
        return {
            "nodes": [
                {"id": claim_id, "type": "claim", "text": f"“{query}”需要结合多来源证据做分层判断。"},
                *[
                    {"id": card.evidence_id, "type": "evidence", "text": card.claim, "source_url": card.source_url}
                    for card in evidence
                ],
            ],
            "edges": [{"from": card.evidence_id, "to": claim_id, "type": "supports"} for card in evidence],
        }

    def _report(
        self,
        query: str,
        research_brief: dict[str, Any],
        sources: list[dict[str, str]],
        evidence: list[EvidenceCard],
        claim_graph: dict[str, Any],
        eval_result: dict[str, Any],
    ) -> str:
        if self._can_use_llm():
            return self._complete(
                [
                    {
                        "role": "system",
                        "content": (
                            "你是严谨的中文 Deep Research 报告 Agent。"
                            "必须结论先行，所有关键判断都带来源编号，如 [src-web-001]。"
                            "不要写空话，不要只复述流程。"
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            "请生成一份可阅读的研究报告，必须包含这些 Markdown 二级标题："
                            "核心结论、证据表、分歧与风险、行动建议、证据链与测评。"
                            f"\n研究问题：{query}"
                            f"\n研究计划：{research_brief}"
                            f"\n来源：\n{_sources_for_prompt(sources)}"
                            f"\n来源质量评分：{score_sources(sources)}"
                            f"\n证据卡片：{[card.model_dump() for card in evidence]}"
                            f"\nClaim Graph：{claim_graph}"
                            f"\nEval：{eval_result}"
                        ),
                    },
                ],
                temperature=0.25,
            )

        self._ensure_llm_optional()
        source_lines = [f"| {s['source_id']} | {s['title']} | {s['snippet']} |" for s in sources]
        evidence_lines = [f"- [{card.evidence_id}] {card.claim} 来源：{card.source_url}" for card in evidence]
        return "\n".join(
            [
                f"# {query} 研究报告",
                "",
                "## 核心结论",
                "",
                "当前问题不能用单一宏观叙事判断，应该拆成岗位需求、候选人区分度、AI 工具影响和个人行动策略。校招岗位更看重可验证项目，低区分度简历会更难通过筛选。",
                "",
                "## 证据表",
                "",
                "| 来源 | 标题 | 关键证据 |",
                "|---|---|---|",
                *source_lines,
                "",
                "## 分歧与风险",
                "",
                "- 不要只用宏观就业难下结论，需要区分城市、学历、方向、项目质量和求职策略。",
                "- Demo 来源只能用于测试，真实分析应使用 Agent-Reach / Exa + LLM 综合。",
                "",
                "## 行动建议",
                "",
                "- 把简历项目做成能运行、能观测、能评测、能解释取舍的完整系统。",
                "- 每个项目点都绑定可展示产物：报告、证据、Trace、Eval、Dashboard。",
                "",
                "## 证据链与测评",
                "",
                *evidence_lines,
                "",
                f"- Claim 支撑率：{eval_result['claim_support_ratio']}",
                f"- 引用覆盖率：{eval_result['citation_coverage']}",
                f"- 来源多样性：{eval_result['source_diversity']}",
            ]
        )

    def _judge_report(
        self,
        query: str,
        report: str,
        evidence: list[EvidenceCard],
        sources: list[dict[str, str]],
    ) -> dict[str, Any] | None:
        if not self._can_use_llm():
            return None
        text = self._complete(
            [
                {"role": "system", "content": "你是 Deep Research 评测 Judge。只输出 JSON。"},
                {
                    "role": "user",
                    "content": (
                        "评估研究报告质量。JSON 字段：overall_score, rubric, missing_points, weak_claims。"
                        "rubric 必须包含 coverage, factuality, citation_validity, depth, actionability，分数 0-1。"
                        f"\n研究问题：{query}"
                        f"\n报告：{report[:5000]}"
                        f"\n证据卡片：{[card.model_dump() for card in evidence]}"
                        f"\n来源：{sources}"
                    ),
                },
            ],
            temperature=0.0,
        )
        payload = parse_json_object(text)
        payload["judge"] = "llm-as-judge"
        return payload

    def _storm_report(
        self,
        query: str,
        research_brief: dict[str, Any],
        sources: list[dict[str, str]],
        evidence: list[EvidenceCard],
        eval_result: dict[str, Any],
    ) -> str:
        outline = _storm_outline(research_brief, evidence)
        references = _reference_lines(sources)
        if self._can_use_llm():
            return self._complete(
                [
                    {
                        "role": "system",
                        "content": (
                            "你是 STORM-style 知识整理报告 Agent。"
                            "先给章节大纲，再按章节写百科式长报告。"
                            "每个关键判断必须带来源编号，如 [src-agent-reach-001]。"
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            "生成 STORM-style Markdown 报告。必须包含："
                            "## 章节大纲、## 正文、至少 3 个 ### 编号章节、## 参考资料。"
                            f"\n研究问题：{query}"
                            f"\n建议大纲：{outline}"
                            f"\n研究计划：{research_brief}"
                            f"\n证据卡片：{[card.model_dump() for card in evidence]}"
                            f"\n来源：\n{_sources_for_prompt(sources)}"
                            f"\n来源质量评分：{score_sources(sources)}"
                            f"\nEval：{eval_result}"
                        ),
                    },
                ],
                temperature=0.25,
            )

        self._ensure_llm_optional()
        body = []
        for index, item in enumerate(outline, start=1):
            related = evidence[(index - 1) :: max(1, len(outline))]
            body.extend(
                [
                    f"### {index}. {item}",
                    "",
                    _section_summary(query, item, related),
                    "",
                ]
            )
        return "\n".join(
            [
                f"# {query} STORM-style 结构化报告",
                "",
                "> STORM-style：先组织章节大纲，再按章节综合证据并保留引用。",
                "",
                "## 章节大纲",
                "",
                *[f"{index}. {item}" for index, item in enumerate(outline, start=1)],
                "",
                "## 正文",
                "",
                *body,
                "## 参考资料",
                "",
                *references,
            ]
        )

    def _reuse_map(self, workflow: dict[str, Any]) -> dict[str, Any]:
        return {
            "base_project": "langchain-ai/open_deep_research",
            "user_facing_engine": "evidencegraph_deepresearch",
            "runtime_reuse": "The local workflow keeps Open Deep Research's clarify/brief/research/final-report structure and adds real retrieval, page extraction, evidence cards, claim graph, eval, and dashboard.",
            "copied_sources": [{"path": path} for path in workflow["copied_source_files"]]
            + [
                {"path": str(self.project_root / "vendor_src" / "open_deep_research" / "langgraph.json")},
                {"path": str(self.project_root / "vendor_src" / "open_deep_research" / "LICENSE")},
            ],
        }

    def _can_use_llm(self) -> bool:
        if self.disable_llm:
            return False
        return not isinstance(self.llm, OpenAICompatibleLLM) or self.llm.configured

    def _complete(self, messages: list[dict[str, str]], *, temperature: float) -> str:
        self.llm_calls += 1
        return self.llm.complete(messages, temperature=temperature)

    def _ensure_llm_optional(self) -> None:
        if self.require_llm:
            raise RuntimeError("真实研究模式需要配置 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL。")

    @staticmethod
    def _event(
        trace: TraceWriter,
        run: ResearchRun,
        phase: str,
        event_type: str,
        message: str,
        payload: dict[str, Any] | None = None,
        *,
        agent_id: str | None = None,
        span_id: str | None = None,
        parent_span_id: str | None = None,
        status: str | None = None,
        duration_ms: int | None = None,
    ) -> None:
        trace.append(
            TraceEvent(
                run_id=run.run_id,
                phase=phase,
                event_type=event_type,
                message=message,
                agent_id=agent_id,
                span_id=span_id,
                parent_span_id=parent_span_id,
                status=status,
                duration_ms=duration_ms,
                payload=payload or {},
            )
        )


def _sources_for_prompt(sources: list[dict[str, str]]) -> str:
    blocks = []
    for source in sources:
        blocks.append(
            "\n".join(
                [
                    f"source_id: {source['source_id']}",
                    f"title: {source['title']}",
                    f"url: {source['url']}",
                    f"quality: {source.get('quality', {})}",
                    f"snippet: {source.get('snippet', '')}",
                    f"content: {(source.get('content') or '')[:3000]}",
                ]
            )
        )
    return "\n\n---\n\n".join(blocks)


def _storm_outline(research_brief: dict[str, Any], evidence: list[EvidenceCard]) -> list[str]:
    sub_questions = [str(item).strip() for item in research_brief.get("sub_questions", []) if str(item).strip()]
    if len(sub_questions) >= 3:
        return sub_questions[:5]
    titles = [card.title for card in evidence[:3]]
    fallback = ["背景与问题定义", "关键证据与趋势", "风险分歧与行动建议"]
    return (sub_questions + titles + fallback)[: max(3, min(5, len(sub_questions + titles + fallback)))]


def _reference_lines(sources: list[dict[str, str]]) -> list[str]:
    return [f"- [{source['source_id']}] {source['title']}：{source['url']}" for source in sources]


def _section_summary(query: str, heading: str, evidence: list[EvidenceCard]) -> str:
    if not evidence:
        return f"围绕“{query}”的“{heading}”部分仍需要补充更多来源。"
    lines = [f"本节围绕“{heading}”整理证据："]
    for card in evidence:
        lines.append(f"- {card.claim} [{card.evidence_id}] 来源：{card.source_url}")
    return "\n".join(lines)


def _normalize_evidence_card(card: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(card)
    confidence = normalized.get("confidence", 0.75)
    normalized["confidence"] = _normalize_confidence(confidence)
    normalized.setdefault("evidence_id", "ev-unknown")
    normalized.setdefault("source_url", "")
    normalized.setdefault("title", "")
    normalized.setdefault("claim", "")
    normalized.setdefault("quote", "")
    return normalized


def _normalize_confidence(value: Any) -> float:
    if isinstance(value, int | float):
        return _clamp_confidence(float(value))
    if isinstance(value, str):
        cleaned = value.strip().lower()
        label_map = {
            "high": 0.9,
            "medium": 0.65,
            "mid": 0.65,
            "low": 0.35,
            "高": 0.9,
            "中": 0.65,
            "低": 0.35,
        }
        if cleaned in label_map:
            return label_map[cleaned]
        if cleaned.endswith("%"):
            try:
                return _clamp_confidence(float(cleaned.rstrip("%")) / 100)
            except ValueError:
                return 0.75
        try:
            return _clamp_confidence(float(cleaned))
        except ValueError:
            return 0.75
    return 0.75


def _clamp_confidence(value: float) -> float:
    if value > 1:
        value = value / 100
    return round(min(1.0, max(0.0, value)), 4)


class _OfflineRuntimeModel:
    """Deterministic local adapter used only when no runtime model is configured."""

    def __init__(self, tool_names: set[str] | None = None) -> None:
        self._tool_names = tool_names or set()

    def bind_tools(self, schemas: list[Any]) -> "_OfflineRuntimeModel":
        return _OfflineRuntimeModel({schema.__name__ for schema in schemas})

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        if "ConductResearch" in self._tool_names:
            if any(isinstance(message, ToolMessage) for message in messages):
                return _tool_call_message("ResearchComplete", {}, "offline-supervisor-complete")
            question = _runtime_question(messages)
            return _tool_call_message(
                "ConductResearch",
                {"research_topic": question},
                "offline-supervisor-research",
            )

        if "search_web" in self._tool_names:
            if any(isinstance(message, ToolMessage) for message in messages):
                return _tool_call_message("ResearchComplete", {}, "offline-research-complete")
            return _tool_call_message(
                "search_web",
                {"query": _runtime_topic(messages), "max_results": 5},
                "offline-research-search",
            )

        return AIMessage(content="Offline research summary.")


def _tool_call_message(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def _runtime_question(messages: list[Any]) -> str:
    for message in messages:
        if isinstance(message, HumanMessage) and str(message.content).startswith("Research question: "):
            return str(message.content).split("\n", 1)[0].removeprefix("Research question: ")
    return "offline research"


def _runtime_topic(messages: list[Any]) -> str:
    for message in messages:
        content = str(getattr(message, "content", ""))
        if content.startswith("Research the assigned topic") and "Topic: " in content:
            return content.rsplit("Topic: ", 1)[1]
    return "offline research"


def _supports_runtime_model(candidate: Any) -> bool:
    return callable(getattr(candidate, "bind_tools", None)) and callable(
        getattr(candidate, "ainvoke", None)
    )


def _build_runtime_component(
    factory: Callable[..., Any],
    *args: Any,
    **optional_kwargs: Any,
) -> Any:
    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory(*args)

    accepted_kwargs: dict[str, Any] = {}
    for name, value in optional_kwargs.items():
        try:
            signature.bind_partial(*args, **accepted_kwargs, **{name: value})
        except TypeError:
            continue
        accepted_kwargs[name] = value
    return factory(*args, **accepted_kwargs)
