from __future__ import annotations

from datetime import UTC, datetime
from typing import Any


def build_timeline(events: list[dict[str, Any]]) -> dict[str, Any]:
    if not events:
        return _empty_timeline()

    parsed = [(event, _parse_timestamp(event.get("timestamp"))) for event in events]
    valid_timestamps = [timestamp for _, timestamp in parsed if timestamp is not None]
    total_duration = _duration_seconds(valid_timestamps)

    grouped: dict[str, list[tuple[dict[str, Any], datetime | None]]] = {}
    order: list[str] = []
    for event, timestamp in parsed:
        phase = event.get("phase", "unknown")
        if phase not in grouped:
            grouped[phase] = []
            order.append(phase)
        grouped[phase].append((event, timestamp))

    phases = []
    for phase in order:
        phase_events = grouped[phase]
        timed_events = [item for item in phase_events if item[1] is not None]
        started = min(timed_events, key=lambda item: item[1]) if timed_events else None
        ended = max(timed_events, key=lambda item: item[1]) if timed_events else None
        phases.append(
            {
                "phase": phase,
                "event_count": len(phase_events),
                "duration_seconds": _duration_seconds(
                    [timestamp for _, timestamp in timed_events if timestamp is not None]
                ),
                "started_at": started[0].get("timestamp") if started else None,
                "ended_at": ended[0].get("timestamp") if ended else None,
                "events": [event for event, _ in phase_events],
            }
        )

    agents: dict[str, dict[str, Any]] = {}
    for event in events:
        agent_id = event.get("agent_id")
        if not agent_id:
            continue
        agent = agents.setdefault(
            agent_id,
            {
                "agent_id": agent_id,
                "span_id": None,
                "parent_span_id": None,
                "status": None,
                "duration_ms": None,
            },
        )
        if str(event.get("event_type", "")).startswith("agent_"):
            for key in ("span_id", "parent_span_id", "status", "duration_ms"):
                if event.get(key) is not None:
                    agent[key] = event[key]

    return {
        "total_duration_seconds": total_duration,
        "phases": phases,
        "agent_count": len(agents),
        "tool_call_count": sum(
            1 for event in events if event.get("event_type") == "tool_started"
        ),
        "agents": agents,
    }


def _empty_timeline() -> dict[str, Any]:
    return {
        "total_duration_seconds": 0.0,
        "phases": [],
        "agent_count": 0,
        "tool_call_count": 0,
        "agents": {},
    }


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _duration_seconds(timestamps: list[datetime]) -> float:
    if len(timestamps) < 2:
        return 0.0
    return round((max(timestamps) - min(timestamps)).total_seconds(), 4)
