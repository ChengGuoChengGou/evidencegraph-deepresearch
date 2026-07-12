import asyncio

import pytest
from langchain_core.messages import AIMessage, ToolMessage

import evidencegraph_dr.runtime.researcher as researcher_module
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
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def researcher_state(*, max_tool_calls=2, tool_call_iterations=0):
    return {
        "run_id": "run-1",
        "unit": ResearchUnit(unit_id="unit-1", topic="Python employment", status="planned"),
        "researcher_messages": [],
        "sources": [],
        "raw_notes": [],
        "tool_call_iterations": tool_call_iterations,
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


def test_researcher_traces_agent_and_real_tool_with_stable_parented_spans():
    events = []
    graph = build_researcher_graph(
        FakeResearchModel(),
        RuntimeTools(
            retrieve=lambda query, retriever, max_sources: [
                {"title": "Python jobs", "url": "https://example.com/jobs", "snippet": query}
            ],
            page_reader=lambda url: None,
        ),
        trace_event=lambda **event: events.append(event),
    )

    asyncio.run(graph.ainvoke(researcher_state()))

    researcher_events = [event for event in events if event["event_type"].startswith("agent_")]
    tool_events = [event for event in events if event["event_type"].startswith("tool_")]
    assert [event["event_type"] for event in researcher_events] == ["agent_started", "agent_completed"]
    assert researcher_events[0]["agent_id"] == "researcher-unit-1"
    assert researcher_events[0]["parent_span_id"] == "supervisor-run-1"
    assert researcher_events[0]["span_id"] == researcher_events[1]["span_id"]
    assert [event["event_type"] for event in tool_events] == ["tool_started", "tool_completed"]
    assert tool_events[0]["span_id"] == tool_events[1]["span_id"] == (
        "tool-run-1-unit-1-search-1"
    )
    assert tool_events[0]["parent_span_id"] == researcher_events[0]["span_id"]
    assert tool_events[1]["payload"]["result_count"] == 1
    assert tool_events[1]["duration_ms"] >= 0


def test_researcher_traces_failed_tool_with_error_summary():
    events = []
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "search_web",
                    "args": {"query": "failure", "max_results": 1},
                    "id": "search-failed",
                    "type": "tool_call",
                }],
            ),
            AIMessage(content="No sources."),
        ]
    )

    def failing_retrieve(query, retriever, max_sources):
        raise RuntimeError("offline failure")

    graph = build_researcher_graph(
        model,
        RuntimeTools(retrieve=failing_retrieve, page_reader=lambda url: None),
        trace_event=lambda **event: events.append(event),
    )

    asyncio.run(graph.ainvoke(researcher_state(max_tool_calls=1)))

    failed = next(event for event in events if event["event_type"] == "tool_failed")
    assert failed["status"] == "failed"
    assert failed["payload"]["error"] == "offline failure"
    assert failed["duration_ms"] >= 0


def test_researcher_model_exception_emits_same_span_agent_failed_and_reraises():
    events = []
    graph = build_researcher_graph(
        ScriptedModel([RuntimeError("researcher model failure")]),
        RuntimeTools(retrieve=lambda query, retriever, max_sources: [], page_reader=lambda url: None),
        trace_event=lambda **event: events.append(event),
    )

    with pytest.raises(RuntimeError, match="researcher model failure"):
        asyncio.run(graph.ainvoke(researcher_state()))

    assert [event["event_type"] for event in events] == ["agent_started", "agent_failed"]
    assert events[0]["span_id"] == events[1]["span_id"]
    assert events[1]["payload"]["error"] == "researcher model failure"


def test_researcher_tool_node_exception_emits_agent_failed_and_reraises(monkeypatch):
    events = []
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "search_web",
                    "args": {"query": "failure", "max_results": 1},
                    "id": "search-crash",
                    "type": "tool_call",
                }],
            )
        ]
    )

    async def crash_tool(*args, **kwargs):
        raise RuntimeError("researcher tool node failure")

    monkeypatch.setattr(researcher_module, "execute_tool_safely", crash_tool)
    graph = build_researcher_graph(
        model,
        RuntimeTools(retrieve=lambda query, retriever, max_sources: [], page_reader=lambda url: None),
        trace_event=lambda **event: events.append(event),
    )

    with pytest.raises(RuntimeError, match="researcher tool node failure"):
        asyncio.run(graph.ainvoke(researcher_state()))

    assert events[-1]["event_type"] == "agent_failed"
    assert events[0]["span_id"] == events[-1]["span_id"]
    assert events[-1]["payload"]["error"] == "researcher tool node failure"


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

    assert result["tool_call_iterations"] == 0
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


def test_researcher_executes_only_one_of_two_searches_when_budget_is_one():
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_web",
                        "args": {"query": "first", "max_results": 1},
                        "id": "search-1",
                        "type": "tool_call",
                    },
                    {
                        "name": "search_web",
                        "args": {"query": "second", "max_results": 1},
                        "id": "search-2",
                        "type": "tool_call",
                    },
                ],
            ),
            AIMessage(content="Budget-limited summary."),
        ]
    )
    searches = []
    graph = build_researcher_graph(
        model,
        RuntimeTools(
            retrieve=lambda query, retriever, max_sources: searches.append(query) or [],
            page_reader=lambda url: None,
        ),
    )

    result = asyncio.run(graph.ainvoke(researcher_state(max_tool_calls=1)))

    tool_messages = [
        message
        for message in result["researcher_messages"]
        if isinstance(message, ToolMessage)
    ]
    assert searches == ["first"]
    assert result["tool_call_iterations"] == 1
    assert [message.tool_call_id for message in tool_messages] == ["search-1", "search-2"]
    assert "budget" in str(tool_messages[1].content).lower()


def test_final_budget_round_emits_one_tool_message_for_every_mixed_call():
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_web",
                        "args": {"query": "last search", "max_results": 1},
                        "id": "search-last",
                        "type": "tool_call",
                    },
                    {
                        "name": "read_page",
                        "args": {"url": "https://example.com/allowed"},
                        "id": "read-skipped",
                        "type": "tool_call",
                    },
                    {
                        "name": "ResearchComplete",
                        "args": {},
                        "id": "complete-last",
                        "type": "tool_call",
                    },
                ],
            ),
            AIMessage(content="Final mixed summary."),
        ]
    )
    searches = []
    reads = []
    state = researcher_state(max_tool_calls=2, tool_call_iterations=1)
    state["sources"] = [
        {
            "title": "Allowed",
            "url": "https://example.com/allowed",
            "canonical_url": "https://example.com/allowed",
            "source_id": "src-allowed",
            "research_unit_ids": ["unit-1"],
        }
    ]
    graph = build_researcher_graph(
        model,
        RuntimeTools(
            retrieve=lambda query, retriever, max_sources: searches.append(query) or [],
            page_reader=lambda url: reads.append(url)
            or {"content": "read", "extraction_method": "test", "fetched_at": "now"},
            url_validator=lambda url: None,
        ),
    )

    result = asyncio.run(graph.ainvoke(state))

    tool_messages = [
        message
        for message in result["researcher_messages"]
        if isinstance(message, ToolMessage)
    ]
    assert searches == ["last search"]
    assert reads == []
    assert result["tool_call_iterations"] == 2
    assert [message.tool_call_id for message in tool_messages] == [
        "search-last",
        "read-skipped",
        "complete-last",
    ]
    assert "budget" in str(tool_messages[1].content).lower()
    assert str(tool_messages[2].content) == "Research complete."


def test_read_page_rejects_url_not_already_present_in_unit_sources():
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_page",
                        "args": {"url": "https://example.com/arbitrary"},
                        "id": "read-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="No arbitrary read."),
        ]
    )
    reads = []
    graph = build_researcher_graph(
        model,
        RuntimeTools(
            retrieve=lambda query, retriever, max_sources: [],
            page_reader=lambda url: reads.append(url),
            url_validator=lambda url: None,
        ),
    )

    result = asyncio.run(graph.ainvoke(researcher_state(max_tool_calls=1)))

    read_message = next(
        message
        for message in result["researcher_messages"]
        if isinstance(message, ToolMessage) and message.tool_call_id == "read-1"
    )
    assert reads == []
    assert result["tool_call_iterations"] == 1
    assert "search results" in str(read_message.content).lower()


def test_same_message_search_result_cannot_authorize_read_page():
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_web",
                        "args": {"query": "find allowed", "max_results": 1},
                        "id": "search-1",
                        "type": "tool_call",
                    },
                    {
                        "name": "read_page",
                        "args": {"url": "https://example.com/new"},
                        "id": "read-1",
                        "type": "tool_call",
                    },
                ],
            ),
            AIMessage(content="Same-turn read rejected."),
        ]
    )
    reads = []
    graph = build_researcher_graph(
        model,
        RuntimeTools(
            retrieve=lambda query, retriever, max_sources: [
                {"title": "New", "url": "https://example.com/new", "snippet": query}
            ],
            page_reader=lambda url: reads.append(url),
            url_validator=lambda url: None,
        ),
    )

    result = asyncio.run(graph.ainvoke(researcher_state(max_tool_calls=2)))

    read_message = next(
        message
        for message in result["researcher_messages"]
        if isinstance(message, ToolMessage) and message.tool_call_id == "read-1"
    )
    assert reads == []
    assert result["tool_call_iterations"] == 2
    assert "search results" in str(read_message.content).lower()


def test_read_page_accepts_existing_source_canonical_url():
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_page",
                        "args": {"url": "https://example.com/article"},
                        "id": "read-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Read allowed source."),
        ]
    )
    reads = []
    state = researcher_state(max_tool_calls=1)
    state["sources"] = [
        {
            "title": "Article",
            "url": "https://example.com/article?utm_source=test",
            "canonical_url": "https://example.com/article",
            "source_id": "src-article",
            "research_unit_ids": ["unit-1"],
        }
    ]
    graph = build_researcher_graph(
        model,
        RuntimeTools(
            retrieve=lambda query, retriever, max_sources: [],
            page_reader=lambda url: reads.append(url)
            or {"content": "allowed", "extraction_method": "test", "fetched_at": "now"},
            url_validator=lambda url: None,
        ),
    )

    result = asyncio.run(graph.ainvoke(state))

    assert reads == ["https://example.com/article"]
    assert result["tool_call_iterations"] == 1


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


def test_cancellation_stops_without_compression_llm():
    model = ScriptedModel([])
    events = []
    tools = RuntimeTools(
        retrieve=lambda query, retriever, max_sources: [],
        page_reader=lambda url: None,
    )
    graph = build_researcher_graph(
        model,
        tools,
        cancel_requested=lambda run_id: True,
        trace_event=lambda **event: events.append(event),
    )

    result = asyncio.run(graph.ainvoke(researcher_state()))

    assert result["tool_call_iterations"] == 0
    assert result["compressed_research"] == ""
    assert result["unit"].status == "failed"
    assert result["unit"].error == "Research cancelled"
    assert events[-1]["event_type"] == "agent_failed"
    assert events[-1]["status"] == "failed"
    assert events[-1]["payload"]["error"] == "Research cancelled"
    assert len(model.invocations) == 0


def test_cancellation_after_research_turn_skips_compression_llm():
    model = ScriptedModel([AIMessage(content="Uncompressed evidence.")])
    cancellation_checks = iter([False, False, True])
    graph = build_researcher_graph(
        model,
        RuntimeTools(
            retrieve=lambda query, retriever, max_sources: [],
            page_reader=lambda url: None,
        ),
        cancel_requested=lambda run_id: next(cancellation_checks),
    )

    result = asyncio.run(graph.ainvoke(researcher_state()))

    assert len(model.invocations) == 1
    assert result["compressed_research"] == ""
    assert result["raw_notes"] == ["Uncompressed evidence."]
    assert result["unit"].status == "failed"


def test_cancellation_before_tool_execution_preserves_tool_call_protocol():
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
                    },
                    {
                        "name": "read_page",
                        "args": {"url": "https://example.com/jobs"},
                        "id": "read-1",
                        "type": "tool_call",
                    },
                ],
            ),
        ]
    )
    tool_calls = []
    cancellation_checks = iter([False, True])
    tools = RuntimeTools(
        retrieve=lambda query, retriever, max_sources: tool_calls.append("search"),
        page_reader=lambda url: tool_calls.append("read"),
    )
    graph = build_researcher_graph(
        model,
        tools,
        cancel_requested=lambda run_id: next(cancellation_checks),
    )

    result = asyncio.run(graph.ainvoke(researcher_state()))

    cancellation_messages = [
        message
        for message in result["researcher_messages"]
        if isinstance(message, ToolMessage)
    ]
    assert tool_calls == []
    assert [message.tool_call_id for message in cancellation_messages] == ["search-1", "read-1"]
    assert all("cancel" in str(message.content).lower() for message in cancellation_messages)
    assert result["compressed_research"] == ""
    assert len(model.invocations) == 1


def test_researcher_at_budget_compresses_before_another_model_or_tool_round():
    model = ScriptedModel([AIMessage(content="Already-budgeted summary.")])
    tool_calls = []
    graph = build_researcher_graph(
        model,
        RuntimeTools(
            retrieve=lambda query, retriever, max_sources: tool_calls.append("search"),
            page_reader=lambda url: tool_calls.append("read"),
        ),
    )

    result = asyncio.run(
        graph.ainvoke(researcher_state(max_tool_calls=2, tool_call_iterations=2))
    )

    assert tool_calls == []
    assert result["tool_call_iterations"] == 2
    assert result["compressed_research"] == "Already-budgeted summary."
    assert len(model.invocations) == 1


def test_compression_retries_up_to_three_attempts_then_succeeds():
    model = ScriptedModel(
        [
            AIMessage(content="Enough evidence."),
            RuntimeError("compression failure 1"),
            RuntimeError("compression failure 2"),
            AIMessage(content="Recovered compression."),
        ]
    )
    graph = build_researcher_graph(
        model,
        RuntimeTools(retrieve=lambda query, retriever, max_sources: [], page_reader=lambda url: None),
    )

    result = asyncio.run(graph.ainvoke(researcher_state()))

    assert result["compressed_research"] == "Recovered compression."
    assert len(model.invocations) == 4


def test_compression_exhaustion_returns_failed_degraded_result_with_trace():
    events = []
    model = ScriptedModel(
        [
            AIMessage(content="Uncompressed evidence."),
            RuntimeError("compression failure 1"),
            RuntimeError("compression failure 2"),
            RuntimeError("compression failure 3"),
        ]
    )
    graph = build_researcher_graph(
        model,
        RuntimeTools(retrieve=lambda query, retriever, max_sources: [], page_reader=lambda url: None),
        trace_event=lambda **event: events.append(event),
    )

    result = asyncio.run(graph.ainvoke(researcher_state()))

    assert result["compressed_research"] == (
        "Error synthesizing research report: maximum compression attempts exceeded"
    )
    assert result["raw_notes"] == ["Uncompressed evidence."]
    assert result["unit"].status == "failed"
    assert result["unit"].error == "Research compression failed after 3 attempts"
    assert events[-1]["event_type"] == "agent_failed"
    assert events[-1]["payload"]["degraded"] is True
    assert events[-1]["payload"]["error"] == result["unit"].error
    assert len(model.invocations) == 4


def test_failed_search_can_recover_with_a_later_successful_search():
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_web",
                        "args": {"query": "first query", "max_results": 1},
                        "id": "search-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_web",
                        "args": {"query": "recovery query", "max_results": 1},
                        "id": "search-2",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Recovered research summary."),
        ]
    )
    attempts = 0

    def retrieve_with_recovery(query, retriever, max_sources):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("temporary search failure")
        return [
            {
                "title": "Recovered source",
                "url": "https://example.com/recovered",
                "snippet": query,
            }
        ]

    graph = build_researcher_graph(
        model,
        RuntimeTools(retrieve=retrieve_with_recovery, page_reader=lambda url: None),
    )

    result = asyncio.run(graph.ainvoke(researcher_state(max_tool_calls=2)))

    assert result["unit"].status == "completed"
    assert result["unit"].error is None
    assert result["sources"][0]["research_unit_ids"] == ["unit-1"]
    assert result["compressed_research"] == "Recovered research summary."
