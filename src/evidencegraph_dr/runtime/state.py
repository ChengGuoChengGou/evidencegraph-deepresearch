from __future__ import annotations

import hashlib
import operator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph import add_messages
from pydantic import BaseModel, Field

from evidencegraph_dr.runtime.config import ResearchBudget
from evidencegraph_dr.source_identity import canonicalize_url, merge_sources


class ResearchUnit(BaseModel):
    unit_id: str
    topic: str
    search_queries: list[str] = Field(default_factory=list)
    status: Literal["planned", "running", "completed", "failed"]
    iteration: int = 0
    source_ids: list[str] = Field(default_factory=list)
    summary: str = ""
    error: str | None = None


class ResearchGraphState(TypedDict, total=False):
    run_id: str
    query: str
    retriever: str
    max_sources: int
    messages: Annotated[list[BaseMessage], add_messages]
    research_brief: dict[str, Any]
    supervisor_messages: Annotated[list[BaseMessage], add_messages]
    research_units: Annotated[list[ResearchUnit], merge_research_units]
    sources: Annotated[list[dict[str, Any]], merge_source_updates]
    raw_notes: Annotated[list[str], operator.add]
    compressed_notes: Annotated[list[str], operator.add]
    evidence_cards: list[dict[str, Any]]
    claim_graph: dict[str, Any]
    report: str
    eval_result: dict[str, Any]
    budget: ResearchBudget
    status: str
    error: str | None


class ResearcherState(TypedDict, total=False):
    run_id: str
    unit: ResearchUnit
    researcher_messages: Annotated[list[BaseMessage], add_messages]
    sources: Annotated[list[dict[str, Any]], merge_source_updates]
    raw_notes: Annotated[list[str], operator.add]
    compressed_research: str
    tool_call_iterations: int
    budget: ResearchBudget
    error: str | None


def stable_research_unit_id(run_id: str, topic: str) -> str:
    normalized_topic = " ".join(topic.split())
    payload = f"{run_id}\n{normalized_topic}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"unit-{digest}"


def merge_research_units(
    current: list[ResearchUnit] | None,
    updates: list[ResearchUnit] | None,
) -> list[ResearchUnit]:
    merged = {unit.unit_id: unit for unit in current or []}
    for unit in updates or []:
        merged[unit.unit_id] = unit
    return list(merged.values())


def merge_source_updates(
    current: list[dict[str, Any]] | None,
    updates: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    sources = [*(current or []), *(updates or [])]
    merged = merge_sources([_source_for_merge(source) for source in sources])
    research_unit_ids_by_url: dict[str, list[str]] = {}

    for source in sources:
        canonical_url = canonicalize_url(
            str(source.get("canonical_url") or source.get("url", ""))
        )
        if not canonical_url:
            continue
        research_unit_ids = research_unit_ids_by_url.setdefault(canonical_url, [])
        for unit_id in source.get("research_unit_ids", []):
            if unit_id not in research_unit_ids:
                research_unit_ids.append(unit_id)

    for source in merged:
        research_unit_ids = research_unit_ids_by_url.get(source["canonical_url"])
        if research_unit_ids:
            source["research_unit_ids"] = research_unit_ids

    return merged


def _source_for_merge(source: dict[str, Any]) -> dict[str, Any]:
    item = dict(source)
    item.setdefault("url", item.get("canonical_url", ""))
    item.setdefault("search_query", item.get("search_queries", []))
    item.setdefault("retrieval_round", item.get("retrieval_rounds", []))
    return item
