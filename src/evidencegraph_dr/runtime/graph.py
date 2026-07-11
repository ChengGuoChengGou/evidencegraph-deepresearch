from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from evidencegraph_dr.runtime.control import RunControl
from evidencegraph_dr.runtime.state import ResearchGraphState


Stage = Callable[[ResearchGraphState], dict[str, Any] | None]
Supervisor = Callable[[ResearchGraphState], dict[str, Any] | None]


@dataclass(frozen=True)
class RuntimeDependencies:
    """Runtime services captured by graph node closures, never graph state."""

    research_brief: Stage
    supervisor_graph: Supervisor
    build_evidence: Stage
    build_claim_graph: Stage
    build_report: Stage
    build_eval: Stage
    write_artifacts: Stage
    trace_event: Callable[..., None]
    check_control: Callable[[ResearchGraphState], RunControl | None]


NODES = [
    "initialize_run",
    "write_research_brief",
    "research_supervisor",
    "prepare_evidence",
    "build_claim_graph",
    "generate_report",
    "evaluate",
    "finalize_run",
    "cancelled",
]

EDGES = [
    ["__start__", "initialize_run"],
    ["initialize_run", "write_research_brief"],
    ["write_research_brief", "research_supervisor"],
    ["research_supervisor", "prepare_evidence"],
    ["prepare_evidence", "build_claim_graph"],
    ["build_claim_graph", "generate_report"],
    ["generate_report", "evaluate"],
    ["evaluate", "finalize_run"],
    ["finalize_run", "__end__"],
    ["cancelled", "__end__"],
]


def build_research_graph(
    dependencies: RuntimeDependencies,
    supervisor_graph: Supervisor | Any | None = None,
    checkpointer: Any = None,
) -> Any:
    """Compile the main research flow around existing domain stages."""

    research_supervisor = supervisor_graph or dependencies.supervisor_graph

    def run_stage(stage: Stage, state: ResearchGraphState) -> dict[str, Any]:
        return stage(state) or {}

    def initialize_run(state: ResearchGraphState) -> dict[str, Any]:
        dependencies.trace_event(state, "run_initialized")
        return {"status": "running"}

    def write_research_brief(state: ResearchGraphState) -> dict[str, Any]:
        return run_stage(dependencies.research_brief, state)

    def run_supervisor(state: ResearchGraphState) -> dict[str, Any]:
        if hasattr(research_supervisor, "ainvoke"):
            ainvoke = research_supervisor.ainvoke
            if "config" in inspect.signature(ainvoke).parameters:
                # The async subgraph must not inherit the main graph's synchronous saver.
                result = asyncio.run(
                    ainvoke(
                        state,
                        config={"configurable": {"__pregel_checkpointer": None}},
                    )
                )
            else:
                result = asyncio.run(ainvoke(state))
        elif hasattr(research_supervisor, "invoke"):
            result = research_supervisor.invoke(state)
        else:
            result = research_supervisor(state)
        return result or {}

    def prepare_evidence(state: ResearchGraphState) -> dict[str, Any]:
        return run_stage(dependencies.build_evidence, state)

    def build_claim_graph(state: ResearchGraphState) -> dict[str, Any]:
        return run_stage(dependencies.build_claim_graph, state)

    def generate_report(state: ResearchGraphState) -> dict[str, Any]:
        return run_stage(dependencies.build_report, state)

    def evaluate(state: ResearchGraphState) -> dict[str, Any]:
        return run_stage(dependencies.build_eval, state)

    def finalize_run(state: ResearchGraphState) -> dict[str, Any]:
        update = run_stage(dependencies.write_artifacts, state)
        return {**update, "status": "completed"}

    def cancelled(_: ResearchGraphState) -> dict[str, Any]:
        return {"status": "cancelled"}

    def controlled(node: Stage, next_node: str):
        def run(state: ResearchGraphState) -> Command:
            control = dependencies.check_control(state)
            if control and control.cancel_requested:
                return Command(goto="cancelled")
            if control and control.pause_requested:
                interrupt({"reason": "pause_requested", "run_id": state["run_id"]})
            return Command(update=node(state) or {}, goto=next_node)

        return run

    builder = StateGraph(ResearchGraphState)
    builder.add_node("initialize_run", controlled(initialize_run, "write_research_brief"))
    builder.add_node(
        "write_research_brief", controlled(write_research_brief, "research_supervisor")
    )
    builder.add_node("research_supervisor", controlled(run_supervisor, "prepare_evidence"))
    builder.add_node("prepare_evidence", controlled(prepare_evidence, "build_claim_graph"))
    builder.add_node("build_claim_graph", controlled(build_claim_graph, "generate_report"))
    builder.add_node("generate_report", controlled(generate_report, "evaluate"))
    builder.add_node("evaluate", controlled(evaluate, "finalize_run"))
    builder.add_node("finalize_run", controlled(finalize_run, END))
    builder.add_node("cancelled", cancelled)
    builder.add_edge(START, "initialize_run")
    builder.add_edge("cancelled", END)
    return builder.compile(checkpointer=checkpointer)
