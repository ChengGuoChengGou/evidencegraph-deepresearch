import asyncio

from langchain_core.messages import AIMessage, ToolMessage

from evidencegraph_dr.runtime.config import ResearchBudget
from evidencegraph_dr.runtime.researcher import build_researcher_graph
from evidencegraph_dr.runtime.state import ResearchUnit
from evidencegraph_dr.runtime.tools import RuntimeTools


class FakeResearchModel:
    def __init__(self):
        self.bound_tool_names = []
        self.responses = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_web",
                        "args": {"query": "Python employment", "max_results": 1},
                        "id": "search-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "ResearchComplete",
                        "args": {},
                        "id": "complete-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Python employment demand remains strong."),
        ]

    def bind_tools(self, tools):
        self.bound_tool_names = [tool.__name__ for tool in tools]
        return self

    async def ainvoke(self, messages):
        return self.responses.pop(0)


class ScriptedModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.invocations = []

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.invocations.append(messages)
        return self.responses.pop(0)


def researcher_state(*, max_tool_calls=2):
    return {
        "run_id": "run-1",
        "unit": ResearchUnit(unit_id="unit-1", topic="Python employment", status="planned"),
        "researcher_messages": [],
        "sources": [],
        "raw_notes": [],
        "tool_call_iterations": 0,
        "budget": ResearchBudget(max_tool_calls_per_researcher=max_tool_calls),
    }


def test_researcher_searches_completes_and_compresses_offline():
    def fake_retrieve(query, retriever, max_sources):
        return [
            {
                "title": "Python jobs",
                "url": "https://example.com/python-jobs",
                "snippet": "Demand remains strong.",
                "retriever": retriever,
            }
        ]

    model = FakeResearchModel()
    graph = build_researcher_graph(
        model,
        RuntimeTools(retrieve=fake_retrieve, page_reader=lambda url: None),
    )

    result = asyncio.run(
        graph.ainvoke(researcher_state())
    )

    assert result["unit"].status == "completed"
    assert model.bound_tool_names == ["search_web", "read_page", "ResearchComplete"]
    assert result["sources"][0]["research_unit_ids"] == ["unit-1"]
    assert result["compressed_research"]


def test_researcher_compresses_when_model_returns_no_tool_calls():
    model = ScriptedModel(
        [
            AIMessage(content="Enough evidence."),
            AIMessage(content="Compressed without tools."),
        ]
    )
    graph = build_researcher_graph(
        model,
        RuntimeTools(retrieve=lambda query, retriever, max_sources: [], page_reader=lambda url: None),
    )

    result = asyncio.run(graph.ainvoke(researcher_state()))

    assert result["tool_call_iterations"] == 1
    assert result["compressed_research"] == "Compressed without tools."


def test_researcher_compresses_at_tool_call_budget():
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_web",
                        "args": {"query": "Python jobs", "max_results": 1},
                        "id": "search-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Budget-limited summary."),
        ]
    )
    graph = build_researcher_graph(
        model,
        RuntimeTools(
            retrieve=lambda query, retriever, max_sources: [
                {"title": "Jobs", "url": "https://example.com/jobs", "snippet": query}
            ],
            page_reader=lambda url: None,
        ),
    )

    result = asyncio.run(graph.ainvoke(researcher_state(max_tool_calls=1)))

    assert result["tool_call_iterations"] == 1
    assert result["compressed_research"] == "Budget-limited summary."
    assert len(model.invocations) == 2


def test_failed_search_returns_tool_error_then_marks_source_less_unit_failed():
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_web",
                        "args": {"query": "Python jobs", "max_results": 1},
                        "id": "search-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "ResearchComplete",
                        "args": {},
                        "id": "complete-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="No evidence was retrieved."),
        ]
    )

    def failing_retrieve(query, retriever, max_sources):
        raise RuntimeError("offline search failure")

    graph = build_researcher_graph(
        model,
        RuntimeTools(retrieve=failing_retrieve, page_reader=lambda url: None),
    )

    result = asyncio.run(graph.ainvoke(researcher_state()))

    second_invocation = model.invocations[1]
    assert isinstance(second_invocation[-1], ToolMessage)
    assert "Error executing tool: offline search failure" in second_invocation[-1].content
    assert result["unit"].status == "failed"
    assert result["unit"].error == "All research tool calls failed"


def test_cancellation_enters_compression_without_another_research_turn():
    model = ScriptedModel([AIMessage(content="Cancelled research summary.")])
    tools = RuntimeTools(
        retrieve=lambda query, retriever, max_sources: [],
        page_reader=lambda url: None,
    )
    tools.cancel_requested = lambda run_id: True
    graph = build_researcher_graph(model, tools)

    result = asyncio.run(graph.ainvoke(researcher_state()))

    assert result["tool_call_iterations"] == 0
    assert result["compressed_research"] == "Cancelled research summary."
    assert len(model.invocations) == 1
