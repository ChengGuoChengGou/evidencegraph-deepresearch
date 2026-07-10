from evidencegraph_dr.source_quality import select_sources


def test_select_sources_deduplicates_scores_and_filters_low_quality_sources():
    sources = [
        {
            "source_id": "src-a",
            "title": "NACE Winter 2026 Salary Survey Executive Summary",
            "url": "https://example.edu/nace-report.pdf",
            "snippet": "official salary report",
            "content": "x" * 500,
        },
        {
            "source_id": "src-b",
            "title": "培训班招生：计算机就业马上逆袭",
            "url": "https://training.example.com/cs",
            "snippet": "课程 推广 招生",
            "content": "buy course",
        },
        {
            "source_id": "src-c",
            "title": "NACE duplicate",
            "url": "https://example.edu/nace-report.pdf",
            "snippet": "duplicate",
            "content": "duplicate",
        },
    ]

    selected, quality = select_sources(sources, max_sources=2)

    assert [source["source_id"] for source in selected] == ["src-a"]
    assert selected[0]["quality"]["tier"] == "high"
    assert quality["discarded_sources"][0]["source_id"] == "src-b"
    assert quality["deduplicated_count"] == 1


def test_quality_annotation_matches_each_source_url_even_when_ids_collide():
    sources = [
        {
            "source_id": "duplicate",
            "title": "Official report",
            "url": "https://example.edu/report",
            "snippet": "official report",
        },
        {
            "source_id": "duplicate",
            "title": "News article",
            "url": "https://news.example.com/article",
            "snippet": "news",
        },
    ]

    selected, _ = select_sources(sources, max_sources=2)

    assert all(source["quality"]["url"] == source["url"] for source in selected)
