from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from typing import Any

from evidencegraph_dr.retriever import retrieve_sources
from evidencegraph_dr.runtime.url_safety import validate_public_http_url
from evidencegraph_dr.source_identity import merge_sources
from evidencegraph_dr.web_extract import read_page


class RuntimeTools:
    def __init__(
        self,
        *,
        retrieve: Callable[[str, str, int], list[dict[str, Any]]] = retrieve_sources,
        page_reader: Callable[[str], Any] = read_page,
        retriever: str = "agent_reach",
        url_validator: Callable[[str], Any] = validate_public_http_url,
    ) -> None:
        self._retrieve = retrieve
        self._page_reader = page_reader
        self._retriever = retriever
        self._url_validator = url_validator

    async def search(
        self,
        query: str,
        max_results: int,
        research_unit_id: str,
    ) -> list[dict[str, Any]]:
        sources = await asyncio.to_thread(self._retrieve, query, self._retriever, max_results)
        prepared_sources = []
        for source in sources:
            item = dict(source)
            item["search_query"] = query
            item["retrieval_round"] = "1"
            item["research_unit_ids"] = [research_unit_id]
            prepared_sources.append(item)

        normalized_sources = merge_sources(prepared_sources)
        for source in normalized_sources:
            source["research_unit_ids"] = [research_unit_id]
        return normalized_sources

    async def read(self, url: str) -> dict[str, Any]:
        await asyncio.to_thread(self._url_validator, url)
        result = await asyncio.to_thread(self._page_reader, url)
        if is_dataclass(result):
            return asdict(result)
        if isinstance(result, dict):
            return dict(result)
        raise TypeError("page_reader must return a dataclass or dictionary")
