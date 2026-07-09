from __future__ import annotations

from typing import Any

from evidencegraph_dr.models import EvidenceCard
from evidencegraph_dr.source_quality import score_sources


BENCHMARK_REFERENCES = [
    "Alibaba-NLP/DeepResearch",
    "Deep Research Bench",
    "BrowseComp",
    "GAIA",
    "FRAMES",
    "GPT Researcher",
    "STORM",
    "Agent-Reach",
]


def basic_metrics(evidence: list[EvidenceCard], claim_graph: dict[str, Any], sources: list[dict[str, str]]) -> dict[str, Any]:
    claim_nodes = [node for node in claim_graph["nodes"] if node["type"] == "claim"]
    supported_claims = {edge["to"] for edge in claim_graph["edges"] if edge["type"] == "supports"}
    source_urls = {source["url"] for source in sources}
    evidence_urls = {card.source_url for card in evidence if card.source_url}
    return {
        "evidence_count": len(evidence),
        "claim_count": len(claim_nodes),
        "claim_support_ratio": round(len(supported_claims) / len(claim_nodes), 4) if claim_nodes else 0.0,
        "citation_coverage": round(len(evidence_urls) / len(source_urls), 4) if source_urls else 0.0,
        "source_diversity": len(source_urls),
        "avg_evidence_confidence": round(sum(card.confidence for card in evidence) / len(evidence), 4) if evidence else 0.0,
    }


def build_eval_result(
    *,
    query: str,
    retriever: str,
    research_brief: dict[str, Any],
    sources: list[dict[str, str]],
    evidence: list[EvidenceCard],
    claim_graph: dict[str, Any],
    report: str,
    llm_calls: int,
    judge_eval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metrics = basic_metrics(evidence, claim_graph, sources)
    citation_eval = _citation_eval(evidence, sources)
    source_quality = score_sources(sources)
    return {
        "basic_metrics": metrics,
        "citation_eval": citation_eval,
        "source_quality": source_quality,
        "judge_eval": judge_eval or _heuristic_judge(report, query),
        "trajectory_eval": _trajectory_eval(retriever, research_brief, sources, llm_calls),
        "leakage_risk": _leakage_risk(query, sources),
        "benchmark_reference": {
            "style": "benchmark-driven Deep Research evaluation",
            "inspired_by": BENCHMARK_REFERENCES,
            "local_dataset": "eval_data/mini_deepresearch_zh.jsonl",
            "pass_at_k_ready": True,
            "notes": [
                "参考 Tongyi DeepResearch 的 benchmark evaluation / Pass@K 思路。",
                "参考 GPT Researcher 的 tracing 观测思路。",
                "参考 STORM 的 citation-first 长报告结构。",
                "参考 Agent-Reach 的 channel/backend health check 思路。",
            ],
        },
        # Compatibility keys for older dashboard/report snippets.
        "evidence_count": metrics["evidence_count"],
        "claim_count": metrics["claim_count"],
        "claim_support_ratio": metrics["claim_support_ratio"],
        "citation_coverage": metrics["citation_coverage"],
        "source_diversity": metrics["source_diversity"],
        "avg_evidence_confidence": metrics["avg_evidence_confidence"],
        "avg_source_quality": source_quality["avg_source_quality"],
    }


def _citation_eval(evidence: list[EvidenceCard], sources: list[dict[str, str]]) -> dict[str, Any]:
    source_urls = {source["url"] for source in sources}
    evidence_urls = {card.source_url for card in evidence if card.source_url}
    cited_known_sources = [card for card in evidence if card.source_url in source_urls]
    citation_accuracy_proxy = round(len(cited_known_sources) / len(evidence), 4) if evidence else 0.0
    weak_citations = [
        {
            "evidence_id": card.evidence_id,
            "reason": "evidence source_url is not in retrieved sources",
            "source_url": card.source_url,
        }
        for card in evidence
        if card.source_url not in source_urls
    ]
    return {
        "citation_coverage": round(len(evidence_urls) / len(source_urls), 4) if source_urls else 0.0,
        "citation_accuracy_proxy": citation_accuracy_proxy,
        "valid_citation_count": len(cited_known_sources),
        "weak_citations": weak_citations,
        "method": "proxy check: evidence source_url must match retrieved source URL; LLM judge can further verify semantic support.",
    }


def _heuristic_judge(report: str, query: str) -> dict[str, Any]:
    rubric = {
        "coverage": _contains_score(report, ["核心结论", "证据表", "行动建议"]),
        "factuality": _contains_score(report, ["来源", "证据", "引用"]),
        "citation_validity": 1.0 if "[" in report and "]" in report else 0.5,
        "depth": _contains_score(report, ["风险", "分歧", "测评"]),
        "actionability": _contains_score(report, ["建议", "应该", "优先"]),
    }
    overall = round(sum(rubric.values()) / len(rubric), 4)
    missing_points = []
    if query and query not in report:
        missing_points.append("报告没有明确回应原始问题")
    if "官方" not in report and "报告" not in report:
        missing_points.append("缺少官方或权威来源交叉验证")
    return {
        "overall_score": overall,
        "rubric": rubric,
        "missing_points": missing_points,
        "weak_claims": [],
        "judge": "heuristic-fallback",
    }


def _trajectory_eval(
    retriever: str,
    research_brief: dict[str, Any],
    sources: list[dict[str, str]],
    llm_calls: int,
) -> dict[str, Any]:
    return {
        "retriever": retriever,
        "tool_calls": 1 if retriever != "demo" else 1,
        "llm_calls": llm_calls,
        "search_queries": research_brief.get("search_queries", []),
        "retrieved_urls": [source["url"] for source in sources],
        "accepted_sources": [source["source_id"] for source in sources if source.get("snippet") or source.get("content")],
        "discarded_sources": [],
        "long_horizon_steps": [
            "research_brief",
            "retrieve_sources",
            "compress_context",
            "build_evidence_cards",
            "build_claim_graph",
            "final_report_generation",
            "evaluate",
        ],
    }


def _leakage_risk(query: str, sources: list[dict[str, str]]) -> dict[str, Any]:
    signals = []
    normalized_query = " ".join(query.lower().split())
    for source in sources:
        title = source.get("title", "").lower()
        snippet = source.get("snippet", "").lower()
        url = source.get("url", "").lower()
        if normalized_query and normalized_query in title:
            signals.append({"source_id": source["source_id"], "signal": "source title contains exact question"})
        if any(token in url for token in ["benchmark", "answer", "solution", "dataset"]):
            signals.append({"source_id": source["source_id"], "signal": "url may expose benchmark answer or dataset"})
        if "reference answer" in snippet or "标准答案" in snippet:
            signals.append({"source_id": source["source_id"], "signal": "snippet may contain reference answer"})
    risk_level = "high" if len(signals) >= 2 else "medium" if signals else "low"
    return {
        "risk_level": risk_level,
        "signals": signals,
        "method": "detect exact-question hits, benchmark mirrors, answer-like source snippets.",
    }


def _contains_score(text: str, terms: list[str]) -> float:
    if not terms:
        return 0.0
    hits = sum(1 for term in terms if term in text)
    return round(hits / len(terms), 4)
