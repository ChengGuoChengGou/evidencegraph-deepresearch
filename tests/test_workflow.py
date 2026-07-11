from pathlib import Path

from evidencegraph_dr.workflow import build_workflow, describe_workflow


def test_runtime_dependencies_are_declared_and_locked():
    root = Path(__file__).resolve().parents[1]
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    lockfile = (root / "uv.lock").read_text(encoding="utf-8")
    for dependency in ("langchain-openai", "langgraph-checkpoint-sqlite"):
        assert dependency in pyproject
        assert dependency in lockfile


def test_workflow_describes_main_research_graph():
    graph = build_workflow()
    description = describe_workflow(graph)

    assert description["framework"] == "langgraph"
    assert description["donor"] == "langchain-ai/open_deep_research"
    assert description["nodes"] == [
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
    assert ["__start__", "initialize_run"] in description["edges"]
    assert ["finalize_run", "__end__"] in description["edges"]
    assert description["compiled_graph_class"]
