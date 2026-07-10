from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx
from bs4 import BeautifulSoup


@dataclass(frozen=True)
class PageReadResult:
    content: str
    extraction_method: str
    fetched_at: str


def read_page(
    url: str,
    *,
    timeout: float = 12.0,
    max_chars: int = 20000,
    http_get: Callable[..., Any] = httpx.get,
) -> PageReadResult:
    fetched_at = datetime.now(UTC).isoformat()
    if not url.strip():
        return PageReadResult("", "unavailable", fetched_at)

    try:
        response = http_get(
            f"https://r.jina.ai/{url}",
            timeout=timeout,
            follow_redirects=True,
            headers={"Accept": "text/plain"},
        )
        response.raise_for_status()
        text = response.text.strip()
        if text:
            return PageReadResult(text[:max_chars], "jina_reader", fetched_at)
    except Exception:
        pass

    return _read_direct_html(
        url,
        timeout=timeout,
        max_chars=max_chars,
        http_get=http_get,
        fetched_at=fetched_at,
    )


def fetch_page_text(url: str, *, timeout: float = 12.0, max_chars: int = 8000) -> str:
    return _read_direct_html(
        url,
        timeout=timeout,
        max_chars=max_chars,
        http_get=httpx.get,
        fetched_at=datetime.now(UTC).isoformat(),
    ).content


def _read_direct_html(
    url: str,
    *,
    timeout: float,
    max_chars: int,
    http_get: Callable[..., Any],
    fetched_at: str,
) -> PageReadResult:
    try:
        response = http_get(
            url,
            timeout=timeout,
            follow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0 EvidenceGraphDeepResearch/0.1",
                "Accept": "text/html,application/xhtml+xml",
            },
        )
        response.raise_for_status()
    except Exception:
        return PageReadResult("", "unavailable", fetched_at)

    content_type = response.headers.get("content-type", "")
    if "text/html" not in content_type and "application/xhtml" not in content_type:
        return PageReadResult("", "unavailable", fetched_at)

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
        tag.decompose()
    text = soup.get_text("\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = text.strip()[:max_chars]
    if not text:
        return PageReadResult("", "unavailable", fetched_at)
    return PageReadResult(text, "direct_html", fetched_at)
