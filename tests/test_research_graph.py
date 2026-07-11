import asyncio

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
