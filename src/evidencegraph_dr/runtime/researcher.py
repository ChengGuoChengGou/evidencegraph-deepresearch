from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from evidencegraph_dr.runtime.state import ResearcherState
from evidencegraph_dr.runtime.tools import RuntimeTools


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
):
    research_model = model.bind_tools([search_web, read_page, ResearchComplete])

    async def researcher(
        state: ResearcherState,
    ) -> Command[Literal["researcher_tools", "compress_research"]]:
        if await _cancel_requested(cancel_requested, state.get("run_id", "")):
            return Command(goto="compress_research")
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
                "tool_call_iterations": state.get("tool_call_iterations", 0) + 1,
                "unit": unit.model_copy(update={"status": "running"}),
            },
        )

    async def researcher_tools(
        state: ResearcherState,
    ) -> Command[Literal["researcher", "compress_research"]]:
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
            return Command(goto="compress_research", update=update)

        if not tool_calls:
            return Command(goto="compress_research")

        observations = await asyncio.gather(
            *[
                execute_tool_safely(tools, tool_call, state["unit"].unit_id)
                for tool_call in tool_calls
            ]
        )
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
            or state["budget"].researcher_exhausted(state.get("tool_call_iterations", 0))
        )
        update: dict[str, Any] = {"researcher_messages": tool_outputs}
        if sources:
            update["sources"] = sources
        return Command(
            goto="compress_research" if should_finish else "researcher",
            update=update,
        )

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
        raw_notes = "\n".join(
            str(message.content)
            for message in researcher_messages
            if isinstance(message, (AIMessage, ToolMessage)) and message.content
        )
        compressed_research = (
            "Error synthesizing research report: maximum compression attempts exceeded"
        )
        for _ in range(3):
            try:
                response = await model.ainvoke(compression_messages)
                compressed_research = str(response.content)
                break
            except Exception:
                continue

        sources = state.get("sources", [])
        failed = not sources and _all_executed_tools_failed(researcher_messages)
        unit = state["unit"].model_copy(
            update={
                "status": "failed" if failed else "completed",
                "summary": compressed_research,
                "source_ids": [source["source_id"] for source in sources],
                "error": "All research tool calls failed" if failed else None,
            }
        )
        return {
            "unit": unit,
            "compressed_research": compressed_research,
            "raw_notes": [raw_notes] if raw_notes else [],
            "error": unit.error,
        }

    builder = StateGraph(ResearcherState)
    builder.add_node("researcher", researcher)
    builder.add_node("researcher_tools", researcher_tools)
    builder.add_node("compress_research", compress_research)
    builder.add_edge(START, "researcher")
    builder.add_edge("compress_research", END)
    return builder.compile(checkpointer=False)


async def execute_tool_safely(
    tools: RuntimeTools,
    tool_call: dict[str, Any],
    research_unit_id: str,
) -> dict[str, Any]:
    try:
        name = tool_call["name"]
        args = tool_call.get("args", {})
        if name == "search_web":
            sources = await tools.search(
                args["query"],
                args.get("max_results", 5),
                research_unit_id,
            )
            return {"content": json.dumps(sources, ensure_ascii=False), "sources": sources}
        if name == "read_page":
            page = await tools.read(args["url"])
            return {"content": json.dumps(page, ensure_ascii=False)}
        if name == "ResearchComplete":
            return {"content": "Research complete."}
        raise ValueError(f"Unknown research tool: {name}")
    except Exception as exc:
        return {"content": f"Error executing tool: {exc}", "failed": True}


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
