from pathlib import Path

from evidencegraph_dr.workflow import build_workflow, describe_workflow


def test_runtime_dependencies_are_declared_and_locked():
    root = Path(__file__).resolve().parents[1]
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    lockfile = (root / "uv.lock").read_text(encoding="utf-8")
    for dependency in ("langchain-openai", "langgraph-checkpoint-sqlite"):
        assert dependency in pyproject
        assert dependency in lockfile


def test_workflow_compiles_open_deep_research_style_graph():
    graph = build_workflow()
    description = describe_workflow(graph)

    assert description["framework"] == "langgraph"
    assert description["donor"] == "langchain-ai/open_deep_research"
    assert description["nodes"] == [
        "clarify_question",
        "write_research_brief",
        "retrieve_sources",
        "compress_context",
        "build_evidence_cards",
        "build_claim_graph",
        "final_report_generation",
        "evaluate",
    ]
    assert description["compiled_graph_class"]
