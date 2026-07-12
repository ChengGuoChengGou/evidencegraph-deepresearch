import asyncio

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from evidencegraph_dr.runtime.checkpoint import checkpoint_context, graph_config
from evidencegraph_dr.runtime.config import ResearchBudget
from evidencegraph_dr.runtime.control import RunControl
from evidencegraph_dr.runtime.graph import RuntimeDependencies, build_research_graph
from evidencegraph_dr.runtime.researcher import build_researcher_graph
from evidencegraph_dr.runtime.state import ResearchUnit
from evidencegraph_dr.runtime.supervisor import build_supervisor_graph
from evidencegraph_dr.runtime.tools import RuntimeTools


def fake_dependencies(calls):
    def stage(name, update):
        def run(state):
            calls.append(name)
            return update(state)

        return run

    return RuntimeDependencies(
        research_brief=stage("brief", lambda state: {"research_brief": {"question": state["query"]}}),
        supervisor_graph=lambda state: {
            "research_units": [
                ResearchUnit(unit_id="unit-1", topic=state["query"], status="completed")
            ],
            "sources": [{"source_id": "src-1", "url": "https://example.test"}],
        },
        build_evidence=stage("evidence", lambda state: {"evidence_cards": [{"id": "ev-1"}]}),
        build_claim_graph=stage("claim_graph", lambda state: {"claim_graph": {"nodes": []}}),
        build_report=stage("report", lambda state: {"report": "report"}),
        build_eval=stage("eval", lambda state: {"eval_result": {"score": 1}}),
        write_artifacts=stage("finalize", lambda state: {}),
        trace_event=lambda state, event_type, **payload: None,
        check_control=lambda state: None,
    )


def fake_supervisor_graph():
    return lambda state: {
        "research_units": [
            ResearchUnit(unit_id="unit-1", topic=state["query"], status="completed")
        ],
        "sources": [{"source_id": "src-1", "url": "https://example.test"}],
    }


def test_workflow_executes_injected_nodes():
    calls = []
    graph = build_research_graph(fake_dependencies(calls), fake_supervisor_graph())

    result = graph.invoke({"run_id": "run-1", "query": "test", "status": "created"})

    assert calls == ["brief", "evidence", "claim_graph", "report", "eval", "finalize"]
    assert result["status"] == "completed"
    assert result["research_units"][0].unit_id == "unit-1"


def test_research_graph_awaits_task5_style_supervisor_subgraph():
    class AsyncSupervisor:
        async def ainvoke(self, state):
            return {
                "research_units": [
                    ResearchUnit(unit_id="unit-async", topic=state["query"], status="completed")
                ]
            }

    graph = build_research_graph(fake_dependencies([]), AsyncSupervisor())

    result = asyncio.run(
        graph.ainvoke({"run_id": "run-1", "query": "test", "status": "created"})
    )

    assert result["research_units"][0].unit_id == "unit-async"


def test_main_graph_checks_control_at_every_node_entry():
    checks = []
    dependencies = fake_dependencies([])
    dependencies = RuntimeDependencies(
        **{
            **dependencies.__dict__,
            "check_control": lambda state: checks.append(state["run_id"]) or RunControl(),
        }
    )
    graph = build_research_graph(dependencies, fake_supervisor_graph())

    result = graph.invoke({"run_id": "run-1", "query": "test", "status": "created"})

    assert result["status"] == "completed"
    assert checks == ["run-1"] * 8


def test_main_graph_cancel_command_skips_remaining_nodes():
    calls = []
    checks = 0
    dependencies = fake_dependencies(calls)

    def check_control(_state):
        nonlocal checks
        checks += 1
        return RunControl(cancel_requested=checks == 4)

    dependencies = RuntimeDependencies(
        **{**dependencies.__dict__, "check_control": check_control}
    )
    graph = build_research_graph(dependencies, fake_supervisor_graph())

    result = graph.invoke({"run_id": "run-1", "query": "test", "status": "created"})

    assert result["status"] == "cancelled"
    assert calls == ["brief"]


def test_main_graph_pause_interrupt_resumes_same_node():
    calls = []
    paused = True
    dependencies = fake_dependencies(calls)

    def check_control(_state):
        return RunControl(pause_requested=paused)

    dependencies = RuntimeDependencies(
        **{**dependencies.__dict__, "check_control": check_control}
    )
    graph = build_research_graph(
        dependencies,
        fake_supervisor_graph(),
        checkpointer=InMemorySaver(),
    )
    config = graph_config("run-1")

    interrupted = graph.invoke(
        {"run_id": "run-1", "query": "test", "status": "created"}, config
    )
    assert interrupted["__interrupt__"][0].value == {
        "reason": "pause_requested",
        "run_id": "run-1",
    }
    assert calls == []

    paused = False
    result = graph.invoke(Command(resume={"action": "continue"}), config)

    assert result["status"] == "completed"
    assert calls == ["brief", "evidence", "claim_graph", "report", "eval", "finalize"]


def test_compiled_nested_graphs_do_not_inherit_parent_sqlite_checkpoint(tmp_path):
    class OfflineModel:
        def __init__(self, tool_names=()):
            self.tool_names = tuple(tool_names)
            self.supervisor_calls = 0

        def bind_tools(self, tools):
            return OfflineModel(tool.__name__ for tool in tools)

        async def ainvoke(self, messages):
            if "ConductResearch" in self.tool_names:
                self.supervisor_calls += 1
                if self.supervisor_calls == 1:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "ConductResearch",
                                "args": {"research_topic": "Offline checkpoint isolation"},
                                "id": "research-1",
                                "type": "tool_call",
                            }
                        ],
                    )
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "ResearchComplete",
                            "args": {},
                            "id": "complete-1",
                            "type": "tool_call",
                        }
                    ],
                )
            if messages[-1].content.startswith("Clean up and compress"):
                return AIMessage(content="Offline deterministic summary.")
            return AIMessage(content="Enough offline evidence.")

    researcher = build_researcher_graph(
        OfflineModel(),
        RuntimeTools(
            retrieve=lambda query, retriever, max_sources: [],
            page_reader=lambda url: None,
        ),
    )
    supervisor = build_supervisor_graph(OfflineModel(), researcher)
    assert researcher.checkpointer is False
    assert supervisor.checkpointer is False

    dependencies = fake_dependencies([])
    dependencies = RuntimeDependencies(
        **{**dependencies.__dict__, "supervisor_graph": supervisor}
    )

    with checkpoint_context(tmp_path / "checkpoint.sqlite") as saver:
        graph = build_research_graph(dependencies, supervisor, checkpointer=saver)
        result = graph.invoke(
            {
                "run_id": "run-sqlite",
                "query": "Prove checkpoint isolation offline.",
                "status": "created",
                "budget": ResearchBudget(),
            },
            graph_config("run-sqlite"),
        )
        checkpoint_namespaces = {
            item.config["configurable"].get("checkpoint_ns", "")
            for item in saver.list(graph_config("run-sqlite"))
        }

    assert result["status"] == "completed"
    assert len(result["research_units"]) == 1
    assert result["research_units"][0].status == "completed"
    assert checkpoint_namespaces == {""}
