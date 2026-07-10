from evidencegraph_dr.runtime.config import ResearchBudget
from evidencegraph_dr.runtime.state import (
    ResearchUnit,
    merge_research_units,
    merge_source_updates,
    stable_research_unit_id,
)


def test_research_unit_id_is_stable_for_equivalent_topic():
    first = stable_research_unit_id("run-1", "  Python 就业 趋势 ")
    second = stable_research_unit_id("run-1", "Python 就业 趋势")

    assert first == second


def test_merge_research_units_replaces_same_unit_and_preserves_order():
    unit = ResearchUnit(unit_id="unit-1", topic="A", status="planned")
    completed = unit.model_copy(update={"status": "completed", "summary": "done"})

    merged = merge_research_units([unit], [completed])

    assert len(merged) == 1
    assert merged[0].status == "completed"


def test_merge_source_updates_uses_canonical_url():
    merged = merge_source_updates(
        [
            {
                "source_id": "src-1",
                "canonical_url": "https://example.com/a",
                "search_queries": ["q1"],
            }
        ],
        [
            {
                "source_id": "src-1",
                "canonical_url": "https://example.com/a",
                "search_queries": ["q2"],
            }
        ],
    )

    assert merged[0]["search_queries"] == ["q1", "q2"]


def test_budget_has_deterministic_defaults():
    budget = ResearchBudget()

    assert budget.max_supervisor_iterations == 3
    assert budget.max_concurrent_research_units == 3
    assert budget.max_tool_calls_per_researcher == 6
