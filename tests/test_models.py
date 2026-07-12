from evidencegraph_dr.api import CreateRunRequest
from evidencegraph_dr.models import ResearchRun


def test_research_run_default_max_sources_matches_public_api_default():
    run = ResearchRun(
        run_id="run-default",
        query="Default source count",
        status="created",
        created_at="2026-07-12T00:00:00+00:00",
        updated_at="2026-07-12T00:00:00+00:00",
    )

    assert run.max_sources == CreateRunRequest(query="Default source count").max_sources == 5


def test_research_run_preserves_explicit_max_sources():
    run = ResearchRun(
        run_id="run-explicit",
        query="Explicit source count",
        status="created",
        created_at="2026-07-12T00:00:00+00:00",
        updated_at="2026-07-12T00:00:00+00:00",
        max_sources=2,
    )

    assert run.max_sources == 2
