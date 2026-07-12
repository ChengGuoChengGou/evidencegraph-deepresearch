from __future__ import annotations

from datetime import datetime
from typing import Any


def build_timeline(events: list[dict[str, Any]]) -> dict[str, Any]:
    if not events:
        return _empty_timeline()

    parsed = [(event, _parse_timestamp(event["timestamp"])) for event in events if event.get("timestamp")]
    if not parsed:
        return _empty_timeline()

    total_duration = round((parsed[-1][1] - parsed[0][1]).total_seconds(), 4)
    grouped: dict[str, list[tuple[dict[str, Any], datetime]]] = {}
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
        duration = round((phase_events[-1][1] - phase_events[0][1]).total_seconds(), 4)
        phases.append(
            {
                "phase": phase,
                "event_count": len(phase_events),
                "duration_seconds": duration,
                "started_at": phase_events[0][0]["timestamp"],
                "ended_at": phase_events[-1][0]["timestamp"],
                "events": [event for event, _ in phase_events],
            }
        )

    agents: dict[str, dict[str, Any]] = {}
    for event, _ in parsed:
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
            1 for event, _ in parsed if event.get("event_type") == "tool_started"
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


def _parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))
