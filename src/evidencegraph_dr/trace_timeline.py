from __future__ import annotations

from datetime import datetime
from typing import Any


def build_timeline(events: list[dict[str, Any]]) -> dict[str, Any]:
    if not events:
        return {"total_duration_seconds": 0.0, "phases": []}

    parsed = [(event, _parse_timestamp(event["timestamp"])) for event in events if event.get("timestamp")]
    if not parsed:
        return {"total_duration_seconds": 0.0, "phases": []}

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

    return {"total_duration_seconds": total_duration, "phases": phases}


def _parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))
