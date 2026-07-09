from evidencegraph_dr.trace_timeline import build_timeline


def test_build_timeline_groups_trace_events_and_computes_duration_seconds():
    events = [
        {
            "phase": "retrieve",
            "event_type": "sources_retrieved",
            "message": "检索完成",
            "timestamp": "2026-07-09T16:19:10+00:00",
            "payload": {"source_count": 3},
        },
        {
            "phase": "retrieve",
            "event_type": "source_quality_scored",
            "message": "来源质量评分完成",
            "timestamp": "2026-07-09T16:19:15+00:00",
            "payload": {"avg_source_quality": 0.8},
        },
        {
            "phase": "llm",
            "event_type": "report_started",
            "message": "开始报告",
            "timestamp": "2026-07-09T16:19:20+00:00",
            "payload": {},
        },
    ]

    timeline = build_timeline(events)

    assert timeline["total_duration_seconds"] == 10.0
    assert timeline["phases"][0]["phase"] == "retrieve"
    assert timeline["phases"][0]["duration_seconds"] == 5.0
    assert timeline["phases"][0]["event_count"] == 2
    assert timeline["phases"][1]["phase"] == "llm"
