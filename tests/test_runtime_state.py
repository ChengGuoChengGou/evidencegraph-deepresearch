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


def test_research_unit_id_changes_for_a_different_run_or_topic():
    first = stable_research_unit_id("run-1", "Python employment trends")

    assert first != stable_research_unit_id("run-2", "Python employment trends")
    assert first != stable_research_unit_id("run-1", "Python salary trends")


def test_merge_research_units_replaces_same_unit_and_preserves_order():
    unit = ResearchUnit(unit_id="unit-1", topic="A", status="planned")
    completed = unit.model_copy(update={"status": "completed", "summary": "done"})

    merged = merge_research_units([unit], [completed])

    assert len(merged) == 1
    assert merged[0].status == "completed"


def test_merge_research_units_updates_existing_and_appends_new_in_order():
    first = ResearchUnit(unit_id="unit-1", topic="A", status="planned")
    second = ResearchUnit(unit_id="unit-2", topic="B", status="planned")
    completed = first.model_copy(update={"status": "completed"})
    third = ResearchUnit(unit_id="unit-3", topic="C", status="planned")

    merged = merge_research_units([first, second], [completed, third])

    assert [unit.unit_id for unit in merged] == ["unit-1", "unit-2", "unit-3"]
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


def test_merge_source_updates_preserves_research_unit_provenance():
    merged = merge_source_updates(
        [
            {
                "canonical_url": "https://example.com/a",
                "research_unit_ids": ["unit-1"],
            }
        ],
        [
            {
                "canonical_url": "https://example.com/a",
                "research_unit_ids": ["unit-2"],
            }
        ],
    )

    assert merged[0]["research_unit_ids"] == ["unit-1", "unit-2"]


def test_merge_source_updates_keeps_later_enriched_source_fields():
    merged = merge_source_updates(
        [{"url": "https://example.com/a", "title": "Report", "snippet": "Summary"}],
        [
            {
                "url": "https://example.com/a",
                "title": "Report",
                "snippet": "Summary",
                "content": "Full extracted content",
                "content_hash": "hash-1",
                "extraction_method": "direct_html",
            }
        ],
    )

    assert merged[0]["content_hash"] == "hash-1"
    assert merged[0]["extraction_method"] == "direct_html"


def test_merge_source_updates_preserves_url_less_research_unit_provenance():
    merged = merge_source_updates(
        [
            {
                "title": "Shared report",
                "snippet": "Shared evidence",
                "research_unit_ids": ["unit-1"],
            }
        ],
        [
            {
                "title": "Shared report",
                "snippet": "Shared evidence",
                "research_unit_ids": ["unit-2"],
            }
        ],
    )

    assert len(merged) == 1
    assert merged[0]["research_unit_ids"] == ["unit-1", "unit-2"]


def test_merge_source_updates_eliminates_duplicate_research_unit_ids():
    merged = merge_source_updates(
        [
            {
                "title": "Shared report",
                "snippet": "Shared evidence",
                "research_unit_ids": ["unit-1", "unit-1"],
            }
        ],
        [],
    )

    assert merged[0]["research_unit_ids"] == ["unit-1"]


def test_budget_has_deterministic_defaults():
    budget = ResearchBudget()

    assert budget.max_supervisor_iterations == 3
    assert budget.max_concurrent_research_units == 3
    assert budget.max_tool_calls_per_researcher == 6
