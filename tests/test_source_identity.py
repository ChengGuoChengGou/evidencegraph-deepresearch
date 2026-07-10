from evidencegraph_dr.source_identity import canonicalize_url, merge_sources, source_id_for_url


def test_tracking_parameters_do_not_change_source_identity():
    first = "https://Example.com/report/?utm_source=newsletter&year=2026#summary"
    second = "https://example.com/report?year=2026"

    assert canonicalize_url(first) == "https://example.com/report?year=2026"
    assert source_id_for_url(first) == source_id_for_url(second)


def test_different_urls_receive_different_source_ids():
    assert source_id_for_url("https://example.com/a") != source_id_for_url("https://example.com/b")


def test_merge_sources_combines_queries_and_rounds_for_same_url():
    merged = merge_sources(
        [
            {
                "url": "https://example.com/report?utm_source=a",
                "title": "Report",
                "snippet": "short",
                "search_query": "query a",
                "retrieval_round": "1",
            },
            {
                "url": "https://example.com/report",
                "title": "Report",
                "snippet": "longer evidence",
                "search_query": "query b",
                "retrieval_round": "2",
            },
        ]
    )

    assert len(merged) == 1
    assert merged[0]["search_queries"] == ["query a", "query b"]
    assert merged[0]["retrieval_rounds"] == ["1", "2"]
    assert merged[0]["snippet"] == "longer evidence"
