import asyncio

import pytest
from langchain_core.messages import AIMessage

from evidencegraph_dr.runtime.config import ResearchBudget
from evidencegraph_dr.runtime.state import ResearchUnit, stable_research_unit_id
from evidencegraph_dr.runtime.supervisor import build_supervisor_graph


class ScriptedSupervisorModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.bound_tool_names = []
        self.invocations = []

    def bind_tools(self, tools):
        self.bound_tool_names = [tool.__name__ for tool in tools]
        return self

    async def ainvoke(self, messages):
        self.invocations.append(messages)
        return self.responses.pop(0)


class ConcurrencyProbe:
    def __init__(self, parties):
        self.active = 0
        self.max_active = 0
        self.barrier = asyncio.Barrier(parties)

    async def rendezvous(self):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.wait_for(self.barrier.wait(), timeout=2)
        finally:
            self.active -= 1


class ProbeResearcherGraph:
    def __init__(self, concurrency_probe=None):
        self.concurrency_probe = concurrency_probe
        self.invocations = []

    async def ainvoke(self, state):
        self.invocations.append(state)
        if self.concurrency_probe is not None:
            await self.concurrency_probe.rendezvous()

        unit = state["unit"].model_copy(
            update={
                "status": "completed",
                "summary": f"Summary for {state['unit'].topic}",
            }
        )
        return {
            "unit": unit,
            "sources": [
                {
                    "title": unit.topic,
                    "url": f"https://example.com/{unit.unit_id}",
                    "snippet": unit.summary,
                    "research_unit_ids": [unit.unit_id],
                }
            ],
            "compressed_research": unit.summary,
        }


def conduct_research_call(topic, call_id):
    return {
        "name": "ConductResearch",
        "args": {"research_topic": topic},
        "id": call_id,
        "type": "tool_call",
    }


def research_complete_call(call_id="complete-1"):
    return {
        "name": "ResearchComplete",
        "args": {},
        "id": call_id,
        "type": "tool_call",
    }


def supervisor_state(*, budget=None, research_units=None):
    return {
        "run_id": "run-1",
        "query": "Compare Python and Rust employment demand.",
        "supervisor_messages": [],
        "research_units": research_units or [],
        "sources": [],
        "compressed_notes": [],
        "budget": budget or ResearchBudget(),
    }


def test_supervisor_dispatches_two_research_units_in_parallel():
    concurrency_probe = ConcurrencyProbe(parties=2)
    researcher_graph = ProbeResearcherGraph(concurrency_probe)
    model = ScriptedSupervisorModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    conduct_research_call("Python employment", "research-1"),
                    conduct_research_call("Rust employment", "research-2"),
                ],
            ),
            AIMessage(content="", tool_calls=[research_complete_call()]),
        ]
    )
    graph = build_supervisor_graph(model, researcher_graph)

    result = asyncio.run(graph.ainvoke(supervisor_state()))

    assert len(result["research_units"]) == 2
    assert {unit.status for unit in result["research_units"]} == {"completed"}
    assert concurrency_probe.max_active == 2
    assert len(result["sources"]) == 2
    assert len(result["compressed_notes"]) == 2
    assert result["budget"].supervisor_iterations == 2
    assert model.bound_tool_names == ["ConductResearch", "ResearchComplete"]


def test_supervisor_model_failure_emits_failed_trace_and_reraises():
    events = []

    class FailingSupervisorModel:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            raise RuntimeError("supervisor offline failure")

    graph = build_supervisor_graph(
        FailingSupervisorModel(),
        ProbeResearcherGraph(),
        trace_event=lambda **event: events.append(event),
    )

    with pytest.raises(RuntimeError, match="supervisor offline failure"):
        asyncio.run(graph.ainvoke(supervisor_state()))

    assert [event["event_type"] for event in events] == ["agent_started", "agent_failed"]
    assert events[-1]["agent_id"] == "supervisor"
    assert events[-1]["status"] == "failed"
    assert events[-1]["payload"]["error"] == "supervisor offline failure"
    assert events[-1]["duration_ms"] >= 0


def test_supervisor_run_span_stays_open_across_researchers_and_multiple_rounds():
    events = []

    class EventResearcherGraph(ProbeResearcherGraph):
        async def ainvoke(self, state):
            events.append({"event_type": "researcher_invoked"})
            return await super().ainvoke(state)

    model = ScriptedSupervisorModel(
        [
            AIMessage(
                content="",
                tool_calls=[conduct_research_call("Python employment", "research-1")],
            ),
            AIMessage(content="", tool_calls=[research_complete_call()]),
        ]
    )
    graph = build_supervisor_graph(
        model,
        EventResearcherGraph(),
        trace_event=lambda **event: events.append(event),
    )

    asyncio.run(graph.ainvoke(supervisor_state()))

    event_types = [event["event_type"] for event in events]
    assert event_types == ["agent_started", "researcher_invoked", "agent_completed"]
    assert events[0]["span_id"] == events[-1]["span_id"] == "supervisor-run-1"


def test_research_team_exception_fails_open_supervisor_span_and_reraises():
    events = []

    class FailingResearcherGraph:
        async def ainvoke(self, state):
            raise RuntimeError("research team failure")

    model = ScriptedSupervisorModel(
        [
            AIMessage(
                content="",
                tool_calls=[conduct_research_call("Python employment", "research-1")],
            )
        ]
    )
    graph = build_supervisor_graph(
        model,
        FailingResearcherGraph(),
        trace_event=lambda **event: events.append(event),
    )

    with pytest.raises(RuntimeError, match="research team failure"):
        asyncio.run(graph.ainvoke(supervisor_state()))

    assert [event["event_type"] for event in events] == ["agent_started", "agent_failed"]
    assert events[0]["span_id"] == events[1]["span_id"] == "supervisor-run-1"
    assert events[1]["payload"]["error"] == "research team failure"


def test_supervisor_deduplicates_same_topic_within_one_response():
    researcher_graph = ProbeResearcherGraph()
    model = ScriptedSupervisorModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    conduct_research_call("Python employment", "research-1"),
                    conduct_research_call("  Python   employment  ", "research-2"),
                ],
            ),
            AIMessage(content="", tool_calls=[research_complete_call()]),
        ]
    )
    graph = build_supervisor_graph(model, researcher_graph)

    result = asyncio.run(graph.ainvoke(supervisor_state()))

    assert len(result["research_units"]) == 1
    assert len(researcher_graph.invocations) == 1


def test_supervisor_rejects_existing_unit_and_caps_one_response_dispatch():
    existing = ResearchUnit(
        unit_id=stable_research_unit_id("run-1", "Python employment"),
        topic="Python employment",
        status="completed",
    )
    researcher_graph = ProbeResearcherGraph()
    model = ScriptedSupervisorModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    conduct_research_call("Python employment", "research-1"),
                    conduct_research_call("Rust employment", "research-2"),
                    conduct_research_call("Go employment", "research-3"),
                    conduct_research_call("Java employment", "research-4"),
                ],
            ),
            AIMessage(content="", tool_calls=[research_complete_call()]),
        ]
    )
    graph = build_supervisor_graph(model, researcher_graph)

    result = asyncio.run(
        graph.ainvoke(
            supervisor_state(
                budget=ResearchBudget(max_concurrent_research_units=2),
                research_units=[existing],
            )
        )
    )

    assert len(researcher_graph.invocations) == 2
    assert {unit.topic for unit in result["research_units"]} == {
        "Python employment",
        "Rust employment",
        "Go employment",
    }
