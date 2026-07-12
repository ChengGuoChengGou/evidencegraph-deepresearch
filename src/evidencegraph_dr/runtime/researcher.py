from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable
from time import perf_counter
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from evidencegraph_dr.runtime.state import ResearcherState
from evidencegraph_dr.runtime.tools import RuntimeTools
from evidencegraph_dr.source_identity import canonicalize_url


class search_web(BaseModel):
    query: str
    max_results: int = Field(default=5, ge=1)


class read_page(BaseModel):
    url: str


class ResearchComplete(BaseModel):
    pass


def build_researcher_graph(
    model: Any,
    tools: RuntimeTools,
    *,
    cancel_requested: Callable[[str], bool | Awaitable[bool]] = lambda run_id: False,
    trace_event: Callable[..., None] = lambda **event: None,
):
    research_model = model.bind_tools([search_web, read_page, ResearchComplete])
    agent_started_at: dict[str, float] = {}
    terminal_spans: set[str] = set()

    def ensure_agent_started(state: ResearcherState) -> None:
        agent_id, span_id, parent_span_id = _researcher_trace_ids(state)
        if span_id in agent_started_at or span_id in terminal_spans:
            return
        agent_started_at[span_id] = perf_counter()
        trace_event(
            phase="researcher",
            event_type="agent_started",
            message=f"Researcher started for {state['unit'].topic}",
            agent_id=agent_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            status="running",
            payload={"research_unit_id": state["unit"].unit_id},
        )

    def finish_agent(
        state: ResearcherState,
        *,
        failed: bool,
        result_count: int = 0,
        error: str | None = None,
        degraded: bool = False,
    ) -> None:
        agent_id, span_id, parent_span_id = _researcher_trace_ids(state)
        if span_id in terminal_spans:
            return
        terminal_spans.add(span_id)
        started_at = agent_started_at.pop(span_id, None)
        payload: dict[str, Any] = {
            "research_unit_id": state["unit"].unit_id,
            "result_count": result_count,
        }
        if error is not None:
            payload["error"] = error
        if degraded:
            payload["degraded"] = True
        trace_event(
            phase="researcher",
            event_type="agent_failed" if failed else "agent_completed",
            message=f"Researcher {'failed' if failed else 'completed'} for {state['unit'].topic}",
            agent_id=agent_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            status="failed" if failed else "completed",
            duration_ms=_duration_ms(started_at or perf_counter()),
            payload=payload,
        )

    def traced_node(node: Callable[[ResearcherState], Awaitable[Any]]):
        async def run(state: ResearcherState):
            ensure_agent_started(state)
            try:
                return await node(state)
            except Exception as exc:
                finish_agent(state, failed=True, error=str(exc))
                raise

        return run

    async def researcher(
        state: ResearcherState,
    ) -> Command[Literal["researcher_tools", "compress_research", "cancel_research"]]:
        if await _cancel_requested(cancel_requested, state.get("run_id", "")):
            return Command(
                goto="cancel_research",
                update={"unit": state["unit"].model_copy(update={"status": "running"})},
            )
        if state["budget"].researcher_exhausted(state.get("tool_call_iterations", 0)):
            return Command(goto="compress_research")

        unit = state["unit"]
        messages = [
            SystemMessage(
                content=(
                    "Research the assigned topic with the available tools. "
                    "Call ResearchComplete when the research is sufficient. "
                    f"Topic: {unit.topic}"
                )
            ),
            *state.get("researcher_messages", []),
        ]
        response = await research_model.ainvoke(messages)
        return Command(
            goto="researcher_tools",
            update={
                "researcher_messages": [response],
                "unit": unit.model_copy(update={"status": "running"}),
            },
        )

    async def researcher_tools(
        state: ResearcherState,
    ) -> Command[Literal["researcher", "compress_research", "cancel_research"]]:
        messages = state.get("researcher_messages", [])
        most_recent_message = messages[-1]
        tool_calls = getattr(most_recent_message, "tool_calls", [])

        if await _cancel_requested(cancel_requested, state.get("run_id", "")):
            cancellation_outputs = [
                ToolMessage(
                    content="Research cancelled before tool execution.",
                    name=tool_call["name"],
                    tool_call_id=tool_call["id"],
                )
                for tool_call in tool_calls
            ]
            update = (
                {"researcher_messages": cancellation_outputs}
                if cancellation_outputs
                else None
            )
            return Command(goto="cancel_research", update=update)

        if not tool_calls:
            return Command(goto="compress_research")

        executed_tool_calls = state.get("tool_call_iterations", 0)
        remaining_calls = max(
            0,
            state["budget"].max_tool_calls_per_researcher - executed_tool_calls,
        )
        allowed_read_urls = _allowed_read_urls(state)
        observations = []
        attempted_calls = 0
        cancelled = False
        for index, tool_call in enumerate(tool_calls):
            name = tool_call["name"]
            if name == "ResearchComplete":
                observations.append({"content": "Research complete."})
                continue
            if remaining_calls <= 0:
                observations.append(
                    {"content": "Tool call skipped: researcher tool budget exhausted."}
                )
                continue
            if await _cancel_requested(cancel_requested, state.get("run_id", "")):
                cancelled = True
                observations.extend(
                    {"content": "Research cancelled before tool execution."}
                    for _ in tool_calls[index:]
                )
                break
            observations.append(
                await execute_tool_safely(
                    tools,
                    tool_call,
                    state["unit"].unit_id,
                    run_id=state.get("run_id", ""),
                    trace_event=trace_event,
                    allowed_read_urls=allowed_read_urls,
                )
            )
            attempted_calls += 1
            remaining_calls -= 1
        tool_outputs = [
            ToolMessage(
                content=observation["content"],
                name=tool_call["name"],
                tool_call_id=tool_call["id"],
            )
            for observation, tool_call in zip(observations, tool_calls, strict=True)
        ]
        sources = [
            source
            for observation in observations
            for source in observation.get("sources", [])
        ]
        should_finish = (
            any(tool_call["name"] == "ResearchComplete" for tool_call in tool_calls)
            or state["budget"].researcher_exhausted(executed_tool_calls + attempted_calls)
        )
        update: dict[str, Any] = {
            "researcher_messages": tool_outputs,
            "tool_call_iterations": executed_tool_calls + attempted_calls,
        }
        if sources:
            update["sources"] = sources
        return Command(
            goto=(
                "cancel_research"
                if cancelled
                else "compress_research" if should_finish else "researcher"
            ),
            update=update,
        )

    async def cancel_research(state: ResearcherState) -> dict[str, Any]:
        return cancelled_research_result(state)

    def cancelled_research_result(state: ResearcherState) -> dict[str, Any]:
        researcher_messages = state.get("researcher_messages", [])
        raw_notes = _raw_research_notes(researcher_messages)
        sources = state.get("sources", [])
        error = "Research cancelled"
        finish_agent(state, failed=True, result_count=len(sources), error=error)
        return {
            "unit": state["unit"].model_copy(update={"status": "failed", "error": error}),
            "compressed_research": "",
            "raw_notes": [raw_notes] if raw_notes else [],
            "error": error,
        }

    async def compress_research(state: ResearcherState) -> dict[str, Any]:
        researcher_messages = state.get("researcher_messages", [])
        compression_messages = [
            SystemMessage(
                content=(
                    "Compress the research findings into a concise factual summary. "
                    "Preserve useful source details and do not invent evidence."
                )
            ),
            *researcher_messages,
            HumanMessage(content="Clean up and compress the research findings above."),
        ]
        raw_notes = _raw_research_notes(researcher_messages)
        compressed_research = (
            "Error synthesizing research report: maximum compression attempts exceeded"
        )
        compression_error: str | None = None
        compression_succeeded = False
        for _ in range(3):
            if await _cancel_requested(cancel_requested, state.get("run_id", "")):
                return cancelled_research_result(state)
            try:
                response = await model.ainvoke(compression_messages)
                compressed_research = str(response.content)
                compression_succeeded = True
                break
            except Exception as exc:
                compression_error = str(exc)
                continue

        sources = state.get("sources", [])
        tool_failure = not sources and _all_executed_tools_failed(researcher_messages)
        compression_exhausted = not compression_succeeded
        failed = tool_failure or compression_exhausted
        error = None
        if compression_exhausted:
            error = "Research compression failed after 3 attempts"
        elif tool_failure:
            error = "All research tool calls failed"
        unit = state["unit"].model_copy(
            update={
                "status": "failed" if failed else "completed",
                "summary": compressed_research,
                "source_ids": [source["source_id"] for source in sources],
                "error": error,
            }
        )
        finish_agent(
            state,
            failed=failed,
            result_count=len(sources),
            error=error or compression_error,
            degraded=compression_exhausted,
        )
        return {
            "unit": unit,
            "compressed_research": compressed_research,
            "raw_notes": [raw_notes] if raw_notes else [],
            "error": unit.error,
        }

    builder = StateGraph(ResearcherState)
    builder.add_node("researcher", traced_node(researcher))
    builder.add_node("researcher_tools", traced_node(researcher_tools))
    builder.add_node("compress_research", traced_node(compress_research))
    builder.add_node("cancel_research", traced_node(cancel_research))
    builder.add_edge(START, "researcher")
    builder.add_edge("compress_research", END)
    builder.add_edge("cancel_research", END)
    return builder.compile(checkpointer=False)


async def execute_tool_safely(
    tools: RuntimeTools,
    tool_call: dict[str, Any],
    research_unit_id: str,
    *,
    run_id: str = "",
    trace_event: Callable[..., None] = lambda **event: None,
    allowed_read_urls: set[str] | None = None,
) -> dict[str, Any]:
    name = tool_call["name"]
    if name == "ResearchComplete":
        return {"content": "Research complete."}

    agent_id = f"researcher-{research_unit_id}"
    parent_span_id = f"researcher-{run_id}-{research_unit_id}"
    span_id = f"tool-{run_id}-{research_unit_id}-{tool_call['id']}"
    args = tool_call.get("args", {})
    started_at = perf_counter()
    trace_event(
        phase="tool",
        event_type="tool_started",
        message=f"{name} started",
        agent_id=agent_id,
        span_id=span_id,
        parent_span_id=parent_span_id,
        status="running",
        payload={"tool_name": name, "arguments": args},
    )
    try:
        if name == "search_web":
            sources = await tools.search(
                args["query"],
                args.get("max_results", 5),
                research_unit_id,
            )
            _trace_tool_completed(
                trace_event, name, agent_id, span_id, parent_span_id, started_at, len(sources)
            )
            return {"content": json.dumps(sources, ensure_ascii=False), "sources": sources}
        if name == "read_page":
            requested_url = str(args["url"]).strip()
            if not _url_is_allowed(requested_url, allowed_read_urls or set()):
                raise ValueError("URL is not present in this research unit's search results")
            page = await tools.read(requested_url)
            _trace_tool_completed(
                trace_event, name, agent_id, span_id, parent_span_id, started_at, 1
            )
            return {"content": json.dumps(page, ensure_ascii=False)}
        raise ValueError(f"Unknown research tool: {name}")
    except Exception as exc:
        trace_event(
            phase="tool",
            event_type="tool_failed",
            message=f"{name} failed",
            agent_id=agent_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            status="failed",
            duration_ms=_duration_ms(started_at),
            payload={"tool_name": name, "error": str(exc)},
        )
        return {"content": f"Error executing tool: {exc}", "failed": True}


def _researcher_trace_ids(state: ResearcherState) -> tuple[str, str, str]:
    run_id = state.get("run_id", "")
    unit_id = state["unit"].unit_id
    return (
        f"researcher-{unit_id}",
        f"researcher-{run_id}-{unit_id}",
        f"supervisor-{run_id}",
    )


def _trace_tool_completed(
    trace_event: Callable[..., None],
    name: str,
    agent_id: str,
    span_id: str,
    parent_span_id: str,
    started_at: float,
    result_count: int,
) -> None:
    trace_event(
        phase="tool",
        event_type="tool_completed",
        message=f"{name} completed",
        agent_id=agent_id,
        span_id=span_id,
        parent_span_id=parent_span_id,
        status="completed",
        duration_ms=_duration_ms(started_at),
        payload={"tool_name": name, "result_count": result_count},
    )


def _duration_ms(started_at: float) -> int:
    return max(0, round((perf_counter() - started_at) * 1000))


async def _cancel_requested(
    checker: Callable[[str], bool | Awaitable[bool]],
    run_id: str,
) -> bool:
    result = checker(run_id)
    if inspect.isawaitable(result):
        result = await result
    return bool(result)


def _all_executed_tools_failed(messages: list[BaseMessage]) -> bool:
    tool_messages = [
        message
        for message in messages
        if isinstance(message, ToolMessage) and message.name != "ResearchComplete"
    ]
    return bool(tool_messages) and all(
        str(message.content).startswith("Error executing tool:") for message in tool_messages
    )


def _allowed_read_urls(state: ResearcherState) -> set[str]:
    unit_id = state["unit"].unit_id
    allowed: set[str] = set()
    for source in state.get("sources", []):
        research_unit_ids = source.get("research_unit_ids", [])
        if unit_id not in research_unit_ids:
            continue
        for field in ("url", "canonical_url"):
            value = str(source.get(field, "")).strip()
            if value:
                allowed.add(value)
                canonical = canonicalize_url(value)
                if canonical:
                    allowed.add(canonical)
    return allowed


def _url_is_allowed(url: str, allowed_urls: set[str]) -> bool:
    return url in allowed_urls or canonicalize_url(url) in allowed_urls


def _raw_research_notes(messages: list[BaseMessage]) -> str:
    return "\n".join(
        str(message.content)
        for message in messages
        if isinstance(message, (AIMessage, ToolMessage)) and message.content
    )
