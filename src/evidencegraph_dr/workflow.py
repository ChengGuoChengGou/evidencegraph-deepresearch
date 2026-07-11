from __future__ import annotations

from pathlib import Path
from typing import Any

from evidencegraph_dr.runtime.graph import EDGES, NODES, RuntimeDependencies, build_research_graph


def build_workflow(
    dependencies: RuntimeDependencies | None = None,
    supervisor_graph: Any | None = None,
    checkpointer: Any = None,
) -> Any:
    """Backward-compatible entry point for the executable research graph."""

    dependencies = dependencies or _empty_dependencies()
    return build_research_graph(dependencies, supervisor_graph or dependencies.supervisor_graph, checkpointer)


def describe_workflow(graph: Any, project_root: Path | None = None) -> dict[str, Any]:
    root = project_root or Path(__file__).resolve().parents[2]
    donor_base = root / "vendor_src" / "open_deep_research" / "src" / "open_deep_research"
    return {
        "framework": "langgraph",
        "donor": "langchain-ai/open_deep_research",
        "compiled_graph_class": type(graph).__name__,
        "nodes": NODES,
        "edges": EDGES,
        "copied_source_files": [
            str(donor_base / "deep_researcher.py"),
            str(donor_base / "state.py"),
            str(donor_base / "prompts.py"),
            str(donor_base / "configuration.py"),
        ],
    }


def _empty_dependencies() -> RuntimeDependencies:
    def no_op(_: dict[str, Any]) -> dict[str, Any]:
        return {}

    return RuntimeDependencies(
        research_brief=no_op,
        supervisor_graph=no_op,
        build_evidence=no_op,
        build_claim_graph=no_op,
        build_report=no_op,
        build_eval=no_op,
        write_artifacts=no_op,
        trace_event=lambda *_args, **_kwargs: None,
        check_control=lambda _state: None,
    )
