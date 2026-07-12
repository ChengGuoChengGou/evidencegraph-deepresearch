# LangGraph Runtime V1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (- [ ]) syntax for tracking.

**Goal:** Replace the marker-only workflow and monolithic sequential pipeline with a real, resumable LangGraph Supervisor/Researcher runtime while preserving the existing EvidenceGraph artifacts.

**Architecture:** A thin EvidenceGraphPipeline facade compiles a main LangGraph with a Supervisor subgraph and parallel Researcher nodes. Existing Agent-Reach retrieval, page enrichment, evidence, report, and evaluation functions remain the domain implementation behind injected runtime interfaces. Each run owns a SQLite checkpoint database and a JSON control file.

**Tech Stack:** Python 3.12+, LangGraph 1.2.x, langgraph-checkpoint-sqlite 3.x, langchain-openai 1.2.x, FastAPI, Pydantic 2, pytest.

## Global Constraints

- Start from branch codex/langgraph-runtime-v1, based on codex/retrieval-evidence-v1.
- Production code net growth must stay below approximately 900 lines for this phase.
- Reuse Open Deep Research state, supervisor, researcher, Send, retry, and budget patterns before writing local equivalents.
- Keep Agent-Reach / Exa and Jina Reader as the only production web retrieval path in this phase.
- Do not add Redis, Celery, React, a vector database, or a second web search provider.
- Do not store hidden chain-of-thought. Trace only explicit decisions, tool calls, state transitions, errors, timing, and usage.
- All tests must be offline and deterministic.
- Every task uses red-green-refactor and ends with an independently reviewable commit.
- Preserve all existing artifact names and API behavior unless an explicit compatibility test is added.

---

## File Map

Create:

- src/evidencegraph_dr/runtime/__init__.py
- src/evidencegraph_dr/runtime/config.py
- src/evidencegraph_dr/runtime/state.py
- src/evidencegraph_dr/runtime/model.py
- src/evidencegraph_dr/runtime/tools.py
- src/evidencegraph_dr/runtime/researcher.py
- src/evidencegraph_dr/runtime/supervisor.py
- src/evidencegraph_dr/runtime/graph.py
- src/evidencegraph_dr/runtime/checkpoint.py
- src/evidencegraph_dr/runtime/control.py
- tests/test_runtime_state.py
- tests/test_runtime_tools.py
- tests/test_researcher_graph.py
- tests/test_supervisor_graph.py
- tests/test_research_graph.py
- tests/test_checkpoint_resume.py
- tests/test_run_control.py
- docs/code_reuse_map.md

Modify:

- pyproject.toml
- uv.lock
- src/evidencegraph_dr/models.py
- src/evidencegraph_dr/storage.py
- src/evidencegraph_dr/workflow.py
- src/evidencegraph_dr/pipeline.py
- src/evidencegraph_dr/trace_timeline.py
- src/evidencegraph_dr/api.py
- tests/test_pipeline.py
- tests/test_workflow.py
- tests/test_api.py
- README.md

---

### Task 1: Lock Runtime Dependencies And Source Provenance

**Files:**

- Modify: pyproject.toml
- Modify: uv.lock
- Create: docs/code_reuse_map.md
- Test: tests/test_workflow.py

**Interfaces:**

- Produces importable SqliteSaver, ChatOpenAI, Command, Send, and interrupt APIs.
- Produces a source map that every later copied or adapted function must update.

- [ ] **Step 1: Add a failing dependency declaration test**

Add this test to tests/test_workflow.py:

    from pathlib import Path


    def test_runtime_dependencies_are_declared_and_locked():
        root = Path(__file__).resolve().parents[1]
        pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
        lockfile = (root / "uv.lock").read_text(encoding="utf-8")
        for dependency in ("langchain-openai", "langgraph-checkpoint-sqlite"):
            assert dependency in pyproject
            assert dependency in lockfile

- [ ] **Step 2: Run the smoke test**

Run:

    python -m pytest tests/test_workflow.py::test_runtime_dependencies_are_declared_and_locked -v

Expected: FAIL because pyproject.toml and uv.lock do not yet declare both runtime dependencies.

- [ ] **Step 3: Add bounded dependency versions**

Update project dependencies:

    "langgraph>=1.2.4,<2",
    "langchain-openai>=1.2.1,<2",
    "langgraph-checkpoint-sqlite>=3.0.3,<4",

Retain existing FastAPI, Pydantic, httpx, BeautifulSoup, and DDGS declarations.

- [ ] **Step 4: Refresh the lock file**

Run:

    uv lock

Expected: uv.lock contains langchain-openai and langgraph-checkpoint-sqlite, and resolves LangGraph below 2.0.

- [ ] **Step 5: Create the initial reuse map**

Create docs/code_reuse_map.md with this table:

    # Code Reuse Map

    | Local module | Upstream repository | Upstream file | Commit | License | Reuse |
    |---|---|---|---|---|---|
    | runtime/state.py | langchain-ai/open_deep_research | src/open_deep_research/state.py | 408da44 | MIT | state schemas and reducers adapted |
    | runtime/config.py | langchain-ai/open_deep_research | src/open_deep_research/configuration.py | 408da44 | MIT | iteration and concurrency configuration adapted |
    | runtime/researcher.py | langchain-ai/open_deep_research | src/open_deep_research/deep_researcher.py | 408da44 | MIT | researcher loop and compression flow adapted |
    | runtime/supervisor.py | langchain-ai/open_deep_research | src/open_deep_research/deep_researcher.py; src/legacy/multi_agent.py | 408da44 | MIT | supervisor loop and Send dispatch adapted |
    | models.py; trace_timeline.py | MiroMindAI/MiroThinker | apps/miroflow-agent/src/logging/task_logger.py | 1c4253f | Apache-2.0 | structured agent/tool event fields adapted |
    | runtime/tools.py | Panniantong/Agent-Reach | agent_reach/channels/exa_search.py; agent_reach/channels/web.py | e825f67 | MIT | existing Exa and web-reading integration retained |

- [ ] **Step 6: Verify runtime imports**

Run:

    python -c "from langchain_openai import ChatOpenAI; from langgraph.checkpoint.sqlite import SqliteSaver; from langgraph.types import Command, Send, interrupt; print('runtime imports ok')"

Expected: runtime imports ok.

- [ ] **Step 7: Verify and commit**

Run:

    python -m pytest tests/test_workflow.py -q

Expected: all workflow tests pass.

Commit:

    git add pyproject.toml uv.lock docs/code_reuse_map.md tests/test_workflow.py
    git commit -m "build: add langgraph runtime dependencies"

---

### Task 2: Define Runtime Configuration, State, And Reducers

**Files:**

- Create: src/evidencegraph_dr/runtime/__init__.py
- Create: src/evidencegraph_dr/runtime/config.py
- Create: src/evidencegraph_dr/runtime/state.py
- Create: tests/test_runtime_state.py

**Interfaces:**

- Produces ResearchBudget, ResearchUnit, ResearchGraphState, ResearcherState.
- Produces stable_research_unit_id(run_id, topic).
- Produces merge_research_units(current, updates) and merge_source_updates(current, updates).
- Later graph modules consume only these types and reducers.

- [ ] **Step 1: Write failing state tests**

Create tests/test_runtime_state.py:

    from evidencegraph_dr.runtime.config import ResearchBudget
    from evidencegraph_dr.runtime.state import (
        ResearchUnit,
        merge_research_units,
        merge_source_updates,
        stable_research_unit_id,
    )


    def test_research_unit_id_is_stable_for_equivalent_topic():
        first = stable_research_unit_id("run-1", "  Python 就业 趋势 ")
        second = stable_research_unit_id("run-1", "Python 就业 趋势")
        assert first == second


    def test_merge_research_units_replaces_same_unit_and_preserves_order():
        unit = ResearchUnit(unit_id="unit-1", topic="A", status="planned")
        completed = unit.model_copy(update={"status": "completed", "summary": "done"})
        merged = merge_research_units([unit], [completed])
        assert len(merged) == 1
        assert merged[0].status == "completed"


    def test_merge_source_updates_uses_canonical_url():
        merged = merge_source_updates(
            [{"source_id": "src-1", "canonical_url": "https://example.com/a", "search_queries": ["q1"]}],
            [{"source_id": "src-1", "canonical_url": "https://example.com/a", "search_queries": ["q2"]}],
        )
        assert merged[0]["search_queries"] == ["q1", "q2"]


    def test_budget_has_deterministic_defaults():
        budget = ResearchBudget()
        assert budget.max_supervisor_iterations == 3
        assert budget.max_concurrent_research_units == 3
        assert budget.max_tool_calls_per_researcher == 6

- [ ] **Step 2: Run tests to verify missing modules**

Run:

    python -m pytest tests/test_runtime_state.py -v

Expected: collection fails because evidencegraph_dr.runtime does not exist.

- [ ] **Step 3: Implement configuration models**

Create runtime/config.py with:

    from pydantic import BaseModel, Field


    class ResearchBudget(BaseModel):
        max_supervisor_iterations: int = Field(default=3, ge=1, le=10)
        max_concurrent_research_units: int = Field(default=3, ge=1, le=10)
        max_tool_calls_per_researcher: int = Field(default=6, ge=1, le=30)
        max_search_queries: int = Field(default=12, ge=1, le=100)
        max_selected_sources: int = Field(default=8, ge=1, le=30)
        supervisor_iterations: int = 0
        tool_calls: int = 0
        search_queries: int = 0

        def supervisor_exhausted(self) -> bool:
            return self.supervisor_iterations >= self.max_supervisor_iterations

        def researcher_exhausted(self, tool_calls: int) -> bool:
            return tool_calls >= self.max_tool_calls_per_researcher

- [ ] **Step 4: Implement state models and reducers**

Create runtime/state.py. Use Pydantic ResearchUnit and TypedDict graph states. Implement stable IDs with normalized whitespace plus SHA-256. Implement merge_research_units by unit_id and merge_source_updates by calling the existing merge_sources function.

The public signatures must be:

    def stable_research_unit_id(run_id: str, topic: str) -> str

    def merge_research_units(
        current: list[ResearchUnit] | None,
        updates: list[ResearchUnit] | None,
    ) -> list[ResearchUnit]

    def merge_source_updates(
        current: list[dict[str, Any]] | None,
        updates: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]

- [ ] **Step 5: Run tests**

Run:

    python -m pytest tests/test_runtime_state.py -q

Expected: 4 passed.

- [ ] **Step 6: Commit**

    git add src/evidencegraph_dr/runtime tests/test_runtime_state.py
    git commit -m "feat: add research runtime state"

---

### Task 3: Add The OpenAI-Compatible Model And Research Tool Adapters

**Files:**

- Create: src/evidencegraph_dr/runtime/model.py
- Create: src/evidencegraph_dr/runtime/tools.py
- Create: tests/test_runtime_tools.py

**Interfaces:**

- Produces ModelSettings.from_env().
- Produces build_chat_model(settings) returning ChatOpenAI.
- Produces RuntimeTools.search(query, max_results, research_unit_id).
- Produces RuntimeTools.read(url).
- Tools return serializable dictionaries and never mutate graph state directly.

- [ ] **Step 1: Write failing tests**

Create tests/test_runtime_tools.py:

    import asyncio

    from evidencegraph_dr.runtime.model import ModelSettings, build_chat_model
    from evidencegraph_dr.runtime.tools import RuntimeTools


    def test_build_chat_model_uses_openai_compatible_settings():
        model = build_chat_model(
            ModelSettings(api_key="test-key", base_url="https://example.test/v1", model="test-model")
        )
        assert model.model_name == "test-model"
        assert str(model.openai_api_base).rstrip("/") == "https://example.test/v1"


    def test_search_tool_adds_research_unit_provenance():
        def fake_retrieve(query, retriever, max_sources):
            return [{"title": "A", "url": "https://example.com/a", "snippet": query, "retriever": retriever}]

        tools = RuntimeTools(retrieve=fake_retrieve, page_reader=lambda url: None)
        result = asyncio.run(tools.search("query", 2, "unit-1"))
        assert result[0]["research_unit_ids"] == ["unit-1"]
        assert result[0]["search_queries"] == ["query"]

- [ ] **Step 2: Run tests**

Run:

    python -m pytest tests/test_runtime_tools.py -v

Expected: import failures.

- [ ] **Step 3: Implement ModelSettings and build_chat_model**

Create runtime/model.py:

    import os
    from pydantic import BaseModel
    from langchain_openai import ChatOpenAI


    class ModelSettings(BaseModel):
        api_key: str
        base_url: str
        model: str

        @classmethod
        def from_env(cls) -> "ModelSettings":
            return cls(
                api_key=os.getenv("OPENAI_API_KEY", ""),
                base_url=os.getenv("OPENAI_BASE_URL", ""),
                model=os.getenv("OPENAI_MODEL", ""),
            )


    def build_chat_model(settings: ModelSettings, *, temperature: float = 0.0) -> ChatOpenAI:
        if not settings.api_key or not settings.model:
            raise RuntimeError("LangGraph 真实研究模式需要 OPENAI_API_KEY 和 OPENAI_MODEL。")
        return ChatOpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url or None,
            model=settings.model,
            temperature=temperature,
            max_retries=3,
        )

- [ ] **Step 4: Implement RuntimeTools**

RuntimeTools must accept retrieve and page_reader callables for tests. Production defaults wrap retrieve_sources and read_page. Use asyncio.to_thread for both operations. Normalize sources with stable IDs and add research_unit_ids, search_queries, and retrieval_rounds before returning.

- [ ] **Step 5: Run tests**

    python -m pytest tests/test_runtime_tools.py -q

Expected: 2 passed.

- [ ] **Step 6: Commit**

    git add src/evidencegraph_dr/runtime/model.py src/evidencegraph_dr/runtime/tools.py tests/test_runtime_tools.py
    git commit -m "feat: adapt research model and tools"

---

### Task 4: Implement The Researcher Subgraph

**Files:**

- Create: src/evidencegraph_dr/runtime/researcher.py
- Create: tests/test_researcher_graph.py
- Modify: docs/code_reuse_map.md

**Interfaces:**

- Consumes ResearcherState, ResearchBudget, RuntimeTools, and a tool-calling chat model.
- Produces build_researcher_graph(model, tools).
- Graph output contains unit, sources, compressed_research, raw_notes, and tool_call_iterations.

- [ ] **Step 1: Write a failing deterministic Researcher test**

Create a fake model that first returns one search_web tool call and then returns ResearchComplete. Use a fake RuntimeTools search function returning one source.

The main assertion:

    result = asyncio.run(
        graph.ainvoke(
            {
                "run_id": "run-1",
                "unit": ResearchUnit(unit_id="unit-1", topic="Python 就业", status="planned"),
                "researcher_messages": [],
                "sources": [],
                "raw_notes": [],
                "tool_call_iterations": 0,
                "budget": ResearchBudget(max_tool_calls_per_researcher=2),
            }
        )
    )
    assert result["unit"].status == "completed"
    assert result["sources"][0]["research_unit_ids"] == ["unit-1"]
    assert result["compressed_research"]

- [ ] **Step 2: Run the test**

    python -m pytest tests/test_researcher_graph.py -v

Expected: import failure.

- [ ] **Step 3: Copy the upstream control flow**

Adapt these Open Deep Research functions rather than inventing replacements:

- researcher
- researcher_tools
- execute_tool_safely
- compress_research

Use three nodes:

    researcher
    researcher_tools
    compress_research

Use Command goto transitions matching the upstream implementation. Replace Tavily/MCP discovery with RuntimeTools methods.

- [ ] **Step 4: Add deterministic exit conditions**

The Researcher must enter compress_research when:

- the model calls ResearchComplete;
- the model returns no tool calls;
- tool_call_iterations reaches max_tool_calls_per_researcher;
- the run control requests cancellation.

A failed search tool returns a ToolMessage containing the error and does not immediately fail the unit. If every tool call fails and no sources exist, mark the ResearchUnit failed.

- [ ] **Step 5: Run tests**

    python -m pytest tests/test_researcher_graph.py tests/test_runtime_tools.py -q

Expected: all tests pass.

- [ ] **Step 6: Update provenance and commit**

Add the exact copied function names and adaptation notes to docs/code_reuse_map.md.

Commit:

    git add src/evidencegraph_dr/runtime/researcher.py tests/test_researcher_graph.py docs/code_reuse_map.md
    git commit -m "feat: add researcher subgraph"

---

### Task 5: Implement Supervisor Planning And Parallel Send Dispatch

**Files:**

- Create: src/evidencegraph_dr/runtime/supervisor.py
- Create: tests/test_supervisor_graph.py
- Modify: docs/code_reuse_map.md

**Interfaces:**

- Consumes a Supervisor model and compiled Researcher graph.
- Produces build_supervisor_graph(model, researcher_graph).
- Uses Command with a list of Send objects for parallel research.
- Emits merged research_units, sources, compressed_notes, and budget.

- [ ] **Step 1: Write failing parallel dispatch tests**

Test one supervisor response containing two ConductResearch calls. The fake Researcher increments a shared active counter before waiting on an asyncio barrier and decrements it after release.

Required assertions:

    assert len(result["research_units"]) == 2
    assert {unit.status for unit in result["research_units"]} == {"completed"}
    assert concurrency_probe.max_active == 2

Add a second test that sends the same topic twice and asserts only one ResearchUnit is created.

- [ ] **Step 2: Run tests**

    python -m pytest tests/test_supervisor_graph.py -v

Expected: import failure.

- [ ] **Step 3: Adapt upstream Supervisor schemas and loop**

Reuse:

- ConductResearch
- ResearchComplete
- supervisor
- supervisor_tools
- the legacy Command(goto=[Send(...)]) dispatch pattern

The Supervisor nodes must be:

    supervisor
    supervisor_tools
    research_team

The research_team node invokes the Researcher subgraph for one ResearchUnit. The State reducers merge all parallel outputs.

- [ ] **Step 4: Enforce concurrency and duplicate limits**

Take at most max_concurrent_research_units ConductResearch calls from one model response. Reject topics whose stable unit_id already exists. Increment supervisor_iterations exactly once per Supervisor model call.

- [ ] **Step 5: Run tests**

    python -m pytest tests/test_supervisor_graph.py tests/test_researcher_graph.py -q

Expected: all tests pass and the parallel timing assertion is stable.

- [ ] **Step 6: Commit**

    git add src/evidencegraph_dr/runtime/supervisor.py tests/test_supervisor_graph.py docs/code_reuse_map.md
    git commit -m "feat: add parallel research supervisor"

---

### Task 6: Build The Main Research Graph And Convert Pipeline To A Facade

**Files:**

- Create: src/evidencegraph_dr/runtime/graph.py
- Modify: src/evidencegraph_dr/workflow.py
- Modify: src/evidencegraph_dr/pipeline.py
- Create: tests/test_research_graph.py
- Modify: tests/test_pipeline.py
- Modify: tests/test_workflow.py

**Interfaces:**

- Produces RuntimeDependencies containing existing domain stage callables.
- Produces build_research_graph(dependencies, supervisor_graph, checkpointer=None).
- EvidenceGraphPipeline.run_existing delegates orchestration to the compiled graph.
- Existing public Pipeline methods remain available until later cleanup.

- [ ] **Step 1: Write a failing real-workflow test**

Replace the marker-only expectation with:

    def test_workflow_executes_injected_nodes():
        calls = []
        graph = build_research_graph(fake_dependencies(calls), fake_supervisor_graph())
        result = graph.invoke({"run_id": "run-1", "query": "test", "status": "created"})
        assert calls == ["brief", "evidence", "claim_graph", "report", "eval", "finalize"]
        assert result["status"] == "completed"

Keep a separate describe_workflow assertion for node and edge metadata.

- [ ] **Step 2: Write an artifact compatibility test**

Run EvidenceGraphPipeline with fake models and fake retrieval. Assert all original paths still exist:

    workflow
    research_brief
    sources
    compressed_context
    evidence_cards
    claim_graph
    eval
    report
    storm_report

Also assert research_units is written.

- [ ] **Step 3: Run tests**

    python -m pytest tests/test_research_graph.py tests/test_pipeline.py tests/test_workflow.py -v

Expected: failures because the old workflow does not execute stages.

- [ ] **Step 4: Implement RuntimeDependencies**

RuntimeDependencies is a dataclass of callables captured by graph node closures:

    research_brief
    supervisor_graph
    build_evidence
    build_claim_graph
    build_report
    build_eval
    write_artifacts
    trace_event
    check_control

Do not place RuntimeDependencies in graph state.

- [ ] **Step 5: Build the main graph**

Nodes:

    initialize_run
    write_research_brief
    research_supervisor
    prepare_evidence
    build_claim_graph
    generate_report
    evaluate
    finalize_run
    cancelled

Edges:

    START -> initialize_run
    initialize_run -> write_research_brief
    write_research_brief -> research_supervisor
    research_supervisor -> prepare_evidence
    prepare_evidence -> build_claim_graph
    build_claim_graph -> generate_report
    generate_report -> evaluate
    evaluate -> finalize_run
    finalize_run -> END
    cancelled -> END

- [ ] **Step 6: Reduce pipeline.py**

Keep EvidenceGraphPipeline as the API facade. Move orchestration out of run_existing. The facade creates dependencies from its existing methods, compiles the graph, invokes it, writes final status, and returns ResearchRun.

- [ ] **Step 7: Run tests**

    python -m pytest tests/test_research_graph.py tests/test_pipeline.py tests/test_workflow.py -q

Expected: all selected tests pass.

- [ ] **Step 8: Commit**

    git add src/evidencegraph_dr/runtime/graph.py src/evidencegraph_dr/workflow.py src/evidencegraph_dr/pipeline.py tests/test_research_graph.py tests/test_pipeline.py tests/test_workflow.py
    git commit -m "refactor: run research through langgraph"

---

### Task 7: Add Per-Run SQLite Checkpoint And Run Control

**Files:**

- Create: src/evidencegraph_dr/runtime/checkpoint.py
- Create: src/evidencegraph_dr/runtime/control.py
- Modify: src/evidencegraph_dr/models.py
- Modify: src/evidencegraph_dr/storage.py
- Modify: src/evidencegraph_dr/pipeline.py
- Create: tests/test_checkpoint_resume.py
- Create: tests/test_run_control.py

**Interfaces:**

- Produces checkpoint_context(path) yielding SqliteSaver.
- Produces graph_config(run_id).
- Produces RunControlStore.read(), request_pause(), request_cancel(), clear_pause().
- EvidenceGraphPipeline.resume_existing(run_id) resumes from the same thread_id.

- [ ] **Step 1: Write a failing checkpoint recovery test**

Build a graph with a node that increments a durable counter and fails once after the first checkpoint. Invoke it, recreate the graph and checkpointer, then resume.

Required assertion:

    assert final_state["completed_nodes"] == ["first", "second"]
    assert call_counts["first"] == 1
    assert call_counts["second"] == 2

The first node must not run twice.

- [ ] **Step 2: Write failing control tests**

Create tests verifying:

    store.request_pause()
    assert store.read().pause_requested is True
    store.clear_pause()
    assert store.read().pause_requested is False
    store.request_cancel()
    assert store.read().cancel_requested is True

- [ ] **Step 3: Add artifact paths**

Extend ResearchRun output_paths with:

    checkpoint
    control
    research_units

Initialize control.json when creating a run.

- [ ] **Step 4: Implement checkpoint_context**

Use:

    connection = sqlite3.connect(path, check_same_thread=False)
    saver = SqliteSaver(connection)

Close the connection in a finally block. graph_config must return:

    {"configurable": {"thread_id": run_id}}

- [ ] **Step 5: Implement pause, resume, and cancel semantics**

At every main graph node entry:

- cancel_requested returns Command(goto="cancelled");
- pause_requested calls interrupt({"reason": "pause_requested", "run_id": run_id});
- normal execution continues.

resume_existing clears pause and invokes Command(resume={"action": "continue"}) when the checkpoint contains an interrupt.

- [ ] **Step 6: Run tests**

    python -m pytest tests/test_checkpoint_resume.py tests/test_run_control.py tests/test_pipeline.py -q

Expected: all tests pass.

- [ ] **Step 7: Commit**

    git add src/evidencegraph_dr/runtime/checkpoint.py src/evidencegraph_dr/runtime/control.py src/evidencegraph_dr/models.py src/evidencegraph_dr/storage.py src/evidencegraph_dr/pipeline.py tests/test_checkpoint_resume.py tests/test_run_control.py
    git commit -m "feat: persist and resume research runs"

---

### Task 8: Expand Trace Events And Expose Runtime Control APIs

**Files:**

- Modify: src/evidencegraph_dr/models.py
- Modify: src/evidencegraph_dr/trace_timeline.py
- Modify: src/evidencegraph_dr/api.py
- Modify: tests/test_trace_timeline.py
- Modify: tests/test_api.py

**Interfaces:**

- TraceEvent adds agent_id, span_id, parent_span_id, status, duration_ms.
- POST /api/runs/{run_id}/pause requests pause.
- POST /api/runs/{run_id}/resume resumes from Checkpoint.
- POST /api/runs/{run_id}/cancel requests cancellation.
- Existing run, trace, timeline, and artifact endpoints remain compatible.

- [ ] **Step 1: Write failing Trace tests**

Add a timeline test containing Supervisor, two Researcher spans, and two tool spans. Assert:

    timeline["agent_count"] == 3
    timeline["tool_call_count"] == 2
    timeline["agents"]["researcher-unit-1"]["parent_span_id"] == "supervisor-1"

- [ ] **Step 2: Write failing API control tests**

Create a run with fake Pipeline methods and assert:

    POST pause returns status paused or pause_requested
    POST resume invokes resume_existing once
    POST cancel returns status cancel_requested

- [ ] **Step 3: Extend TraceEvent compatibly**

All new fields are optional and default to None so existing trace JSONL remains readable.

Every runtime tool invocation records:

- tool_started
- tool_completed or tool_failed
- agent_id
- span_id
- parent_span_id
- duration_ms
- result_count or error summary

- [ ] **Step 4: Add control endpoints**

Use status code 202 for pause, resume, and cancel requests. Return the updated ResearchRun JSON. Return 409 when resume is requested for a completed or cancelled run.

- [ ] **Step 5: Run tests**

    python -m pytest tests/test_trace_timeline.py tests/test_api.py -q

Expected: all tests pass.

- [ ] **Step 6: Commit**

    git add src/evidencegraph_dr/models.py src/evidencegraph_dr/trace_timeline.py src/evidencegraph_dr/api.py tests/test_trace_timeline.py tests/test_api.py
    git commit -m "feat: expose agent runtime controls"

---

### Task 9: Documentation, Full Verification, And Branch Push

**Files:**

- Modify: README.md
- Modify: docs/code_reuse_map.md
- Modify: docs/superpowers/specs/2026-07-11-langgraph-runtime-v1-design.md if implementation decisions differ

**Interfaces:**

- Documents the real runtime without describing marker-only behavior.
- Documents recovery limits honestly: manual resume after restart, no external worker queue.
- Records exact upstream functions that remain in the final implementation.

- [ ] **Step 1: Update project documentation**

README must describe:

- Supervisor and Researcher responsibilities.
- Parallel research units.
- max concurrency and tool-call budgets.
- checkpoint.sqlite and research_units.json.
- pause, resume, and cancel API behavior.
- the fact that automatic restart recovery is not included.

Do not add public-facing wording about resume packaging or interview storytelling.

- [ ] **Step 2: Run focused runtime tests**

    python -m pytest tests/test_runtime_state.py tests/test_runtime_tools.py tests/test_researcher_graph.py tests/test_supervisor_graph.py tests/test_research_graph.py tests/test_checkpoint_resume.py tests/test_run_control.py -q

Expected: all runtime tests pass.

- [ ] **Step 3: Run the complete test suite**

    python -m pytest -q

Expected: the original 29 tests plus at least 12 new tests pass. Only the existing Starlette/httpx deprecation warning may remain.

- [ ] **Step 4: Report production code size and review duplication**

Run:

    Get-ChildItem src\evidencegraph_dr -Recurse -Filter *.py | Get-Content | Measure-Object -Line

Expected: report the total production Python line count. There is no hard line-count ceiling; remove only unnecessary duplication or locally invented code that should reuse an existing upstream/runtime implementation.

- [ ] **Step 5: Verify repository state**

    git status --short
    git diff --check
    git log --oneline --decorate -12

Expected: no unstaged generated files, no whitespace errors, and each task has a focused commit.

- [ ] **Step 6: Push the feature branch**

    git push -u origin codex/langgraph-runtime-v1

Expected: origin/codex/langgraph-runtime-v1 points to the verified final commit.

---

## Plan Self-Review

- Spec coverage: real Graph, Supervisor, Researcher, Send parallelism, budget, Checkpoint, pause/resume/cancel, Trace, artifact compatibility, tests, and provenance each have an implementation task.
- Scope: dynamic outline, section writer, FACT evaluator, multi-Claim graph, SSE, and frontend redesign remain excluded.
- Type consistency: ResearchBudget and ResearchUnit are created in Task 2 and consumed by Tasks 3 through 8. RuntimeDependencies is created in Task 6 and does not enter graph state.
- Recovery semantics: one Checkpoint database per Run, thread_id equals run_id, resume is manual after process restart.
- Testing: every production task begins with a failing test and uses offline dependency injection.
- No placeholders: every task names exact files, public signatures, commands, expected behavior, and commit messages.
