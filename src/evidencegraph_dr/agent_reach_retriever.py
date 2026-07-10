from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from collections.abc import Callable
from typing import Any

from evidencegraph_dr.source_identity import canonicalize_url, source_id_for_url


CommandRunner = Callable[[list[str]], str]


class AgentReachRetriever:
    """Agent-Reach style retriever using Exa MCP through mcporter."""

    def __init__(self, command_runner: CommandRunner | None = None):
        self.command_runner = command_runner or _run_command

    def search(self, query: str, max_sources: int) -> list[dict[str, str]]:
        output = self.command_runner(
            [
                "mcporter",
                "call",
                "exa.web_search_exa",
                f"query={query}",
                f"numResults={max_sources}",
                "--output",
                "json",
            ]
        )
        payload = json.loads(output)
        text = _text_content(payload)
        parsed = parse_exa_search_text(text)
        if not parsed:
            raise RuntimeError("Agent-Reach/Exa 没有返回可解析的搜索结果。")
        return [
            {
                "source_id": source_id_for_url(item["url"]),
                "title": item["title"],
                "url": item["url"],
                "canonical_url": canonicalize_url(item["url"]),
                "snippet": item["snippet"],
                "content": "",
                "retriever": "agent_reach",
            }
            for item in parsed[:max_sources]
        ]


def parse_exa_search_text(text: str) -> list[dict[str, str]]:
    blocks = re.split(r"\n\s*---\s*\n", text.strip())
    results: list[dict[str, str]] = []
    for block in blocks:
        title = _field(block, "Title")
        url = _field(block, "URL")
        highlights = _field(block, "Highlights", multiline=True)
        if title and url:
            results.append(
                {
                    "title": _clean(title),
                    "url": _clean(url),
                    "snippet": _clean(highlights),
                }
            )
    return results


def _field(block: str, name: str, *, multiline: bool = False) -> str:
    pattern = rf"^{re.escape(name)}:[ \t]*(.*)$"
    match = re.search(pattern, block, flags=re.MULTILINE)
    if not match:
        return ""
    if not multiline:
        return match.group(1).strip()

    start = match.end()
    tail = (match.group(1) + "\n" + block[start:]).strip()
    next_field = re.search(r"\n[A-Z][A-Za-z ]+:\s*", tail)
    if next_field:
        tail = tail[: next_field.start()].strip()
    return tail


def _text_content(payload: dict[str, Any]) -> str:
    content = payload.get("content")
    if isinstance(content, list):
        return "\n\n".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
    return str(payload)


def _run_command(args: list[str]) -> str:
    resolved_args = list(args)
    if resolved_args and resolved_args[0] == "mcporter":
        resolved_args[0] = _mcporter_executable()
    completed = subprocess.run(
        resolved_args,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return completed.stdout


def _mcporter_executable() -> str:
    found = shutil.which("mcporter") or shutil.which("mcporter.cmd")
    if found:
        return found
    common = Path("D:/application/npm-global/mcporter.cmd")
    if common.exists():
        return str(common)
    raise RuntimeError("找不到 mcporter，请先安装并配置 Agent-Reach 推荐的 Exa MCP。")


def _clean(value: object) -> str:
    return " ".join(str(value).split())
