from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph


class EvidenceGraphState(TypedDict, total=False):
    query: str
    clarified: bool
    brief_written: bool
    sources_ready: bool
    context_compressed: bool
    evidence_ready: bool
    claim_graph_ready: bool
    report_ready: bool
    eval_ready: bool


NODES = [
    "clarify_question",
    "write_research_brief",
    "retrieve_sources",
    "compress_context",
    "build_evidence_cards",
    "build_claim_graph",
    "final_report_generation",
    "evaluate",
]


def build_workflow() -> Any:
    builder = StateGraph(EvidenceGraphState)
    builder.add_node("clarify_question", _mark("clarified"))
    builder.add_node("write_research_brief", _mark("brief_written"))
    builder.add_node("retrieve_sources", _mark("sources_ready"))
    builder.add_node("compress_context", _mark("context_compressed"))
    builder.add_node("build_evidence_cards", _mark("evidence_ready"))
    builder.add_node("build_claim_graph", _mark("claim_graph_ready"))
    builder.add_node("final_report_generation", _mark("report_ready"))
    builder.add_node("evaluate", _mark("eval_ready"))

    builder.add_edge(START, "clarify_question")
    builder.add_edge("clarify_question", "write_research_brief")
    builder.add_edge("write_research_brief", "retrieve_sources")
    builder.add_edge("retrieve_sources", "compress_context")
    builder.add_edge("compress_context", "build_evidence_cards")
    builder.add_edge("build_evidence_cards", "build_claim_graph")
    builder.add_edge("build_claim_graph", "final_report_generation")
    builder.add_edge("final_report_generation", "evaluate")
    builder.add_edge("evaluate", END)
    return builder.compile()


def describe_workflow(graph: Any, project_root: Path | None = None) -> dict[str, Any]:
    root = project_root or Path(__file__).resolve().parents[2]
    donor_base = root / "vendor_src" / "open_deep_research" / "src" / "open_deep_research"
    return {
        "framework": "langgraph",
        "donor": "langchain-ai/open_deep_research",
        "compiled_graph_class": type(graph).__name__,
        "nodes": NODES,
        "edges": [
            ["__start__", "clarify_question"],
            ["clarify_question", "write_research_brief"],
            ["write_research_brief", "retrieve_sources"],
            ["retrieve_sources", "compress_context"],
            ["compress_context", "build_evidence_cards"],
            ["build_evidence_cards", "build_claim_graph"],
            ["build_claim_graph", "final_report_generation"],
            ["final_report_generation", "evaluate"],
            ["evaluate", "__end__"],
        ],
        "copied_source_files": [
            str(donor_base / "deep_researcher.py"),
            str(donor_base / "state.py"),
            str(donor_base / "prompts.py"),
            str(donor_base / "configuration.py"),
        ],
    }


def _mark(key: str):
    def node(state: EvidenceGraphState) -> EvidenceGraphState:
        return {**state, key: True}

    return node
