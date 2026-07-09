from __future__ import annotations

from statistics import mean
from typing import Any
from urllib.parse import urlparse


HIGH_AUTHORITY_SUFFIXES = (".gov", ".edu", ".ac.cn", ".edu.cn", ".org")
REPORT_HINTS = ("report", "whitepaper", "研究报告", "年度报告", "调查报告", "数据报告", "统计", "survey")
MEDIA_HINTS = ("reuters", "bloomberg", "caixin", "财新", "36kr", "界面", "经济观察", "thepaper", "澎湃")
LOW_QUALITY_HINTS = (
    "培训",
    "课程",
    "招生",
    "班型",
    "营销",
    "广告",
    "转载",
    "聚合",
    "推广",
    "itheima",
    "csdn",
    "知乎",
    "baijiahao",
    "toutiao",
)


def score_sources(sources: list[dict[str, str]]) -> dict[str, Any]:
    items = [_score_source(source) for source in sources]
    avg_score = round(mean(item["score"] for item in items), 4) if items else 0.0
    low_quality = [item for item in items if item["tier"] == "low"]
    return {
        "avg_source_quality": avg_score,
        "high_quality_count": sum(1 for item in items if item["tier"] == "high"),
        "medium_quality_count": sum(1 for item in items if item["tier"] == "medium"),
        "low_quality_count": len(low_quality),
        "low_quality_sources": low_quality,
        "sources": items,
        "method": "heuristic domain/title/snippet scoring: official reports and reputable media are upweighted; marketing, repost and aggregation pages are downweighted.",
    }


def annotate_sources(sources: list[dict[str, str]]) -> list[dict[str, str]]:
    quality_by_id = {item["source_id"]: item for item in score_sources(sources)["sources"]}
    annotated = []
    for source in sources:
        enriched = dict(source)
        enriched["quality"] = quality_by_id.get(source["source_id"], {})
        annotated.append(enriched)
    return annotated


def select_sources(
    sources: list[dict[str, str]],
    *,
    max_sources: int,
    min_score: float = 0.45,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    deduped: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    deduplicated_count = 0
    for source in sources:
        url = source.get("url", "").strip()
        if url and url in seen_urls:
            deduplicated_count += 1
            continue
        if url:
            seen_urls.add(url)
        deduped.append(source)

    annotated = annotate_sources(deduped)
    accepted = [source for source in annotated if source.get("quality", {}).get("score", 0.0) >= min_score]
    discarded = [source.get("quality", {}) for source in annotated if source.get("quality", {}).get("score", 0.0) < min_score]
    accepted.sort(key=lambda source: source.get("quality", {}).get("score", 0.0), reverse=True)
    selected = accepted[:max_sources]
    quality = score_sources(selected)
    quality["discarded_sources"] = discarded
    quality["deduplicated_count"] = deduplicated_count
    quality["candidate_count"] = len(sources)
    quality["selected_count"] = len(selected)
    quality["min_score"] = min_score
    return selected, quality


def _score_source(source: dict[str, str]) -> dict[str, Any]:
    title = source.get("title", "")
    snippet = source.get("snippet", "")
    url = source.get("url", "")
    host = urlparse(url).netloc.lower()
    text = f"{title} {snippet} {url}".lower()

    score = 0.55
    reasons: list[str] = []

    if any(host.endswith(suffix) for suffix in HIGH_AUTHORITY_SUFFIXES):
        score += 0.25
        reasons.append("official_or_academic_domain")
    if any(hint in text for hint in REPORT_HINTS):
        score += 0.18
        reasons.append("report_or_statistics_signal")
    if any(hint in text for hint in MEDIA_HINTS):
        score += 0.12
        reasons.append("reputable_media_signal")
    if source.get("content") and len(source["content"]) >= 400:
        score += 0.08
        reasons.append("has_extractable_content")
    if any(hint in text for hint in LOW_QUALITY_HINTS):
        score -= 0.28
        reasons.append("marketing_repost_or_aggregation_signal")
    if not snippet and not source.get("content"):
        score -= 0.2
        reasons.append("thin_source_text")

    score = round(min(1.0, max(0.0, score)), 4)
    tier = "high" if score >= 0.75 else "medium" if score >= 0.45 else "low"
    return {
        "source_id": source.get("source_id", ""),
        "title": title,
        "url": url,
        "domain": host,
        "score": score,
        "tier": tier,
        "reasons": reasons or ["general_web_source"],
    }
