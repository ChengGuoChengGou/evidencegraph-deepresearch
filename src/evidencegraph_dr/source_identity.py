from __future__ import annotations

import hashlib
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


TRACKING_QUERY_KEYS = {"fbclid", "gclid", "mc_cid", "mc_eid"}


def canonicalize_url(url: str) -> str:
    value = url.strip()
    if not value:
        return ""

    parts = urlsplit(value)
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    path = parts.path or "/"
    if path != "/":
        path = path.rstrip("/")

    query = [
        (key, item)
        for key, item in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in TRACKING_QUERY_KEYS
    ]
    return urlunsplit((scheme, netloc, path, urlencode(sorted(query)), ""))


def source_id_for_url(url: str, fallback_payload: str = "") -> str:
    identity = canonicalize_url(url) or fallback_payload.strip() or "unknown-source"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    return f"src-web-{digest}"


def content_hash(text: str) -> str:
    normalized = text.strip()
    if not normalized:
        return ""
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def merge_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for source in sources:
        item = dict(source)
        canonical_url = canonicalize_url(str(item.get("url", "")))
        fallback_payload = "\n".join(
            str(item.get(field, "")).strip()
            for field in ("title", "snippet", "content", "retriever")
        )
        source_id = source_id_for_url(canonical_url, fallback_payload)
        item["source_id"] = source_id
        item["canonical_url"] = canonical_url
        item["search_queries"] = _ordered_values(item.pop("search_query", ""))
        item["retrieval_rounds"] = _ordered_values(item.pop("retrieval_round", ""))

        merge_key = canonical_url or source_id
        existing = merged.get(merge_key)
        if existing is None:
            merged[merge_key] = item
            continue

        existing["search_queries"] = _merge_values(existing["search_queries"], item["search_queries"])
        existing["retrieval_rounds"] = _merge_values(existing["retrieval_rounds"], item["retrieval_rounds"])
        for field in ("title", "snippet", "content"):
            if len(str(item.get(field, ""))) > len(str(existing.get(field, ""))):
                existing[field] = item[field]

    return list(merged.values())


def _ordered_values(value: Any) -> list[str]:
    values = value if isinstance(value, list) else [value]
    return list(dict.fromkeys(str(item).strip() for item in values if str(item).strip()))


def _merge_values(first: list[str], second: list[str]) -> list[str]:
    return list(dict.fromkeys([*first, *second]))
