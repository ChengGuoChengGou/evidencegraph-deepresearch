import asyncio

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from evidencegraph_dr.runtime.checkpoint import graph_config
from evidencegraph_dr.runtime.control import RunControl
from evidencegraph_dr.runtime.graph import RuntimeDependencies, build_research_graph
from evidencegraph_dr.runtime.state import ResearchUnit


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
