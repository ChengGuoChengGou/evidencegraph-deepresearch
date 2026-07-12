from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send
from pydantic import BaseModel, Field

from evidencegraph_dr.runtime.config import ResearchBudget
from evidencegraph_dr.runtime.state import (
    ResearchGraphState,
    ResearchUnit,
    stable_research_unit_id,
)


class ConductResearch(BaseModel):
    """Call this tool to conduct research on a specific topic."""

    research_topic: str = Field(
        description=(
            "The topic to research. It must be one detailed, standalone topic."
        )
    )


class ResearchComplete(BaseModel):
    """Call this tool to indicate that the research is complete."""


def build_supervisor_graph(
    model: Any,
    researcher_graph: Any,
    *,
    trace_event: Callable[..., None] = lambda **event: None,
):
    supervisor_model = model.bind_tools([ConductResearch, ResearchComplete])
    started_at_by_span: dict[str, float] = {}
    terminal_spans: set[str] = set()

    def ensure_supervisor_started(state: dict[str, Any]) -> str:
        span_id = f"supervisor-{state.get('run_id', '')}"
        if span_id in started_at_by_span or span_id in terminal_spans:
            return span_id
        started_at_by_span[span_id] = perf_counter()
        budget = state.get("budget", ResearchBudget())
        trace_event(
            phase="supervisor",
            event_type="agent_started",
            message="Supervisor started",
            agent_id="supervisor",
            span_id=span_id,
            parent_span_id=None,
            status="running",
            payload={"iteration": budget.supervisor_iterations + 1},
        )
        return span_id

    def finish_supervisor(
        state: dict[str, Any],
        *,
        failed: bool,
        error: str | None = None,
    ) -> None:
        span_id = ensure_supervisor_started(state)
        if span_id in terminal_spans:
            return
        terminal_spans.add(span_id)
        started_at = started_at_by_span.pop(span_id, None)
        budget = state.get("budget", ResearchBudget())
        payload: dict[str, Any] = {"iterations": budget.supervisor_iterations}
        if error is not None:
            payload["error"] = error
        trace_event(
            phase="supervisor",
            event_type="agent_failed" if failed else "agent_completed",
            message=f"Supervisor {'failed' if failed else 'completed'}",
            agent_id="supervisor",
            span_id=span_id,
            parent_span_id=None,
            status="failed" if failed else "completed",
            duration_ms=max(
                0,
                round((perf_counter() - (started_at or perf_counter())) * 1000),
            ),
            payload=payload,
        )

    def traced_node(node: Callable[[Any], Any]):
        async def run(state: dict[str, Any]):
            ensure_supervisor_started(state)
            try:
                return await node(state)
            except Exception as exc:
                finish_supervisor(state, failed=True, error=str(exc))
                raise

        return run

    async def supervisor(
        state: ResearchGraphState,
    ) -> Command[Literal["supervisor_tools", "__end__"]]:
        budget = state.get("budget", ResearchBudget())
        if budget.supervisor_exhausted():
            finish_supervisor(state, failed=False)
            return Command(goto=END, update={"budget": budget})

        response = await supervisor_model.ainvoke(_supervisor_messages(state))
        return Command(
            goto="supervisor_tools",
            update={
                "supervisor_messages": [response],
                "budget": budget.model_copy(
                    update={
                        "supervisor_iterations": budget.supervisor_iterations + 1
                    }
                ),
            },
        )

    async def supervisor_tools(
        state: ResearchGraphState,
    ) -> Command[Literal["supervisor", "research_team", "__end__"]]:
        supervisor_messages = state.get("supervisor_messages", [])
        if not supervisor_messages:
            finish_supervisor(state, failed=False)
            return Command(goto=END)

        tool_calls = getattr(supervisor_messages[-1], "tool_calls", [])
        if not tool_calls or any(
            tool_call["name"] == "ResearchComplete" for tool_call in tool_calls
        ):
            finish_supervisor(state, failed=False)
            return Command(goto=END)

        budget = state.get("budget", ResearchBudget())
        existing_unit_ids = {
            unit.unit_id for unit in state.get("research_units", [])
        }
        accepted: list[tuple[ResearchUnit, str]] = []
        skipped_messages: list[ToolMessage] = []

        for tool_call in tool_calls:
            if tool_call["name"] != "ConductResearch":
                skipped_messages.append(
                    _tool_message(tool_call, "Unsupported supervisor tool call.")
                )
                continue

            topic = " ".join(str(tool_call.get("args", {}).get("research_topic", "")).split())
            unit_id = stable_research_unit_id(state.get("run_id", ""), topic)
            if not topic or unit_id in existing_unit_ids:
                skipped_messages.append(
                    _tool_message(tool_call, "Skipped duplicate or empty research topic.")
                )
                continue

            if len(accepted) >= budget.max_concurrent_research_units:
                skipped_messages.append(
                    _tool_message(
                        tool_call,
                        "Skipped because the concurrent research unit limit was reached.",
                    )
                )
                continue

            unit = ResearchUnit(unit_id=unit_id, topic=topic, status="planned")
            accepted.append((unit, tool_call["id"]))
            existing_unit_ids.add(unit_id)

        update: dict[str, Any] = {}
        if skipped_messages:
            update["supervisor_messages"] = skipped_messages
        if accepted:
            update["research_units"] = [unit for unit, _ in accepted]
            return Command(
                goto=[
                    Send(
                        "research_team",
                        {
                            "run_id": state.get("run_id", ""),
                            "unit": unit,
                            "budget": budget,
                            "tool_call_id": tool_call_id,
                        },
                    )
                    for unit, tool_call_id in accepted
                ],
                update=update,
            )

        return Command(goto="supervisor", update=update or None)

    async def research_team(state: dict[str, Any]) -> dict[str, Any]:
        result = await researcher_graph.ainvoke(
            {
                "run_id": state.get("run_id", ""),
                "unit": state["unit"],
                "researcher_messages": [],
                "sources": [],
                "raw_notes": [],
                "tool_call_iterations": 0,
                "budget": state["budget"],
            }
        )
        compressed_research = str(result.get("compressed_research", ""))
        update: dict[str, Any] = {
            "research_units": [result["unit"]],
            "supervisor_messages": [
                ToolMessage(
                    content=compressed_research or "Research unit completed.",
                    name="ConductResearch",
                    tool_call_id=state["tool_call_id"],
                )
            ],
        }
        if result.get("sources"):
            update["sources"] = result["sources"]
        if result.get("raw_notes"):
            update["raw_notes"] = result["raw_notes"]
        if compressed_research:
            update["compressed_notes"] = [compressed_research]
        return update

    builder = StateGraph(ResearchGraphState)
    builder.add_node("supervisor", traced_node(supervisor))
    builder.add_node("supervisor_tools", traced_node(supervisor_tools))
    builder.add_node("research_team", traced_node(research_team))
    builder.add_edge(START, "supervisor")
    builder.add_edge("research_team", "supervisor")
    return builder.compile(checkpointer=False)


def _supervisor_messages(state: ResearchGraphState) -> list[Any]:
    query = state.get("query", "")
    compressed_notes = state.get("compressed_notes", [])
    findings = "\n\n".join(compressed_notes) if compressed_notes else "None yet."
    return [
        SystemMessage(
            content=(
                "You are a research supervisor. Delegate independent, detailed topics "
                "with ConductResearch. Call ResearchComplete when the evidence is sufficient."
            )
        ),
        HumanMessage(content=f"Research question: {query}\n\nFindings so far:\n{findings}"),
        *state.get("supervisor_messages", []),
    ]


def _tool_message(tool_call: dict[str, Any], content: str) -> ToolMessage:
    return ToolMessage(
        content=content,
        name=tool_call["name"],
        tool_call_id=tool_call["id"],
    )
