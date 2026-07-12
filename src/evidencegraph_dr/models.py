from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


ENGINE = "evidencegraph_deepresearch"


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class ResearchRun(BaseModel):
    run_id: str
    query: str
    status: str
    engine: str = ENGINE
    created_at: str
    updated_at: str
    retriever: str = "demo"
    max_sources: int = 3
    output_paths: dict[str, str] = Field(default_factory=dict)


class TraceEvent(BaseModel):
    run_id: str
    phase: str
    event_type: str
    message: str
    timestamp: str = Field(default_factory=utc_now)
    agent_id: str | None = None
    span_id: str | None = None
    parent_span_id: str | None = None
    status: str | None = None
    duration_ms: int | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class EvidenceCard(BaseModel):
    evidence_id: str
    source_url: str
    title: str
    claim: str
    quote: str
    confidence: float = 0.75


def create_run(*, runs_dir: Path, query: str, retriever: str, max_sources: int) -> ResearchRun:
    run_id = str(uuid4())
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    now = utc_now()
    return ResearchRun(
        run_id=run_id,
        query=query,
        status="created",
        created_at=now,
        updated_at=now,
        retriever=retriever,
        max_sources=max_sources,
        output_paths={
            "state": str(run_dir / "run_state.json"),
            "trace": str(run_dir / "trace.jsonl"),
            "checkpoint": str(run_dir / "checkpoint.sqlite"),
            "control": str(run_dir / "control.json"),
            "workflow": str(run_dir / "workflow.json"),
            "research_brief": str(run_dir / "research_brief.json"),
            "research_units": str(run_dir / "research_units.json"),
            "sources": str(run_dir / "sources.json"),
            "compressed_context": str(run_dir / "compressed_context.json"),
            "evidence_cards": str(run_dir / "evidence_cards.json"),
            "claim_graph": str(run_dir / "claim_graph.json"),
            "eval": str(run_dir / "eval.json"),
            "reuse_map": str(run_dir / "reuse_map.json"),
            "report": str(run_dir / "report.md"),
            "storm_report": str(run_dir / "storm_report.md"),
        },
    )
