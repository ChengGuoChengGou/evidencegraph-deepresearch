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


def test_build_timeline_aggregates_agents_and_started_tool_calls():
    events = [
        _runtime_event(0, "agent_started", "supervisor", "supervisor-1"),
        _runtime_event(1, "agent_started", "researcher-unit-1", "researcher-1", "supervisor-1"),
        _runtime_event(2, "tool_started", "researcher-unit-1", "tool-search-1", "researcher-1"),
        _runtime_event(3, "tool_completed", "researcher-unit-1", "tool-search-1", "researcher-1"),
        _runtime_event(4, "agent_started", "researcher-unit-2", "researcher-2", "supervisor-1"),
        _runtime_event(5, "tool_started", "researcher-unit-2", "tool-read-1", "researcher-2"),
        _runtime_event(6, "tool_failed", "researcher-unit-2", "tool-read-1", "researcher-2"),
    ]

    timeline = build_timeline(events)

    assert timeline["agent_count"] == 3
    assert timeline["tool_call_count"] == 2
    assert timeline["agents"]["researcher-unit-1"]["parent_span_id"] == "supervisor-1"
    assert timeline["agents"]["researcher-unit-2"]["span_id"] == "researcher-2"
    assert timeline["phases"]
    assert timeline["total_duration_seconds"] == 6.0


def test_timeline_keeps_untimed_events_and_uses_min_max_valid_timestamps():
    events = [
        {
            "phase": "runtime",
            "event_type": "agent_started",
            "agent_id": "supervisor",
            "span_id": "supervisor-1",
            "message": "late",
            "timestamp": "2026-07-12T00:00:10+00:00",
        },
        {
            "phase": "runtime",
            "event_type": "tool_started",
            "agent_id": "researcher-1",
            "span_id": "tool-1",
            "message": "missing timestamp",
        },
        {
            "phase": "runtime",
            "event_type": "tool_completed",
            "agent_id": "researcher-1",
            "span_id": "tool-1",
            "message": "invalid timestamp",
            "timestamp": "not-a-timestamp",
        },
        {
            "phase": "runtime",
            "event_type": "agent_completed",
            "agent_id": "supervisor",
            "span_id": "supervisor-1",
            "message": "early",
            "timestamp": "2026-07-12T00:00:00+00:00",
        },
    ]

    timeline = build_timeline(events)

    assert timeline["total_duration_seconds"] == 10.0
    assert timeline["agent_count"] == 2
    assert timeline["tool_call_count"] == 1
    assert timeline["phases"][0]["event_count"] == 4
    assert timeline["phases"][0]["events"] == events
    assert timeline["phases"][0]["started_at"] == "2026-07-12T00:00:00+00:00"
    assert timeline["phases"][0]["ended_at"] == "2026-07-12T00:00:10+00:00"


def _runtime_event(second, event_type, agent_id, span_id, parent_span_id=None):
    return {
        "phase": "runtime",
        "event_type": event_type,
        "message": event_type,
        "timestamp": f"2026-07-12T00:00:0{second}+00:00",
        "agent_id": agent_id,
        "span_id": span_id,
        "parent_span_id": parent_span_id,
        "status": "failed" if event_type == "tool_failed" else None,
        "duration_ms": 7 if event_type.startswith("tool_") else None,
        "payload": {},
    }
