from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

from evidencegraph_dr.runtime.url_safety import validate_public_http_url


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
    url_validator: Callable[[str], Any] = validate_public_http_url,
) -> PageReadResult:
    fetched_at = datetime.now(UTC).isoformat()
    if not url.strip():
        return PageReadResult("", "unavailable", fetched_at)
    try:
        url_validator(url)
    except ValueError:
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
        url_validator=url_validator,
    )


def fetch_page_text(url: str, *, timeout: float = 12.0, max_chars: int = 8000) -> str:
    return _read_direct_html(
        url,
        timeout=timeout,
        max_chars=max_chars,
        http_get=httpx.get,
        fetched_at=datetime.now(UTC).isoformat(),
        url_validator=validate_public_http_url,
    ).content


def _read_direct_html(
    url: str,
    *,
    timeout: float,
    max_chars: int,
    http_get: Callable[..., Any],
    fetched_at: str,
    url_validator: Callable[[str], Any],
) -> PageReadResult:
    current_url = url
    response = None
    for _ in range(6):
        try:
            url_validator(current_url)
        except ValueError:
            return PageReadResult("", "unavailable", fetched_at)
        try:
            response = http_get(
                current_url,
                timeout=timeout,
                follow_redirects=False,
                headers={
                    "User-Agent": "Mozilla/5.0 EvidenceGraphDeepResearch/0.1",
                    "Accept": "text/html,application/xhtml+xml",
                },
            )
        except Exception:
            return PageReadResult("", "unavailable", fetched_at)
        if response.status_code not in {301, 302, 303, 307, 308}:
            break
        location = response.headers.get("location", "").strip()
        if not location:
            return PageReadResult("", "unavailable", fetched_at)
        current_url = urljoin(current_url, location)
    else:
        return PageReadResult("", "unavailable", fetched_at)

    try:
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
