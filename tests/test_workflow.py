from evidencegraph_dr.workflow import build_workflow, describe_workflow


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
