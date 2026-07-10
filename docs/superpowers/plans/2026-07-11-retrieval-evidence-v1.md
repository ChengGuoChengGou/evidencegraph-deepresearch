# 检索与证据 V1 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**目标：** 修复多 Query 检索中的来源身份和质量信息串线，并在证据抽取前使用 Jina Reader 或直接 HTML 请求补全真实网页正文。

**架构：** 新增独立来源身份模块，集中处理 URL 规范化、稳定 ID、内容哈希和重复来源合并。网页读取模块提供 Jina Reader、直接 HTML、搜索摘要三级降级；Pipeline 通过构造参数接收 Reader，便于无网络测试。

**技术栈：** Python 3.12、Pydantic、httpx、BeautifulSoup、pytest、FastAPI。

## 全局约束

- 保持现有 JSON Artifact 字段向后兼容。
- 不新增外部 Python 依赖。
- 只对最终入选来源读取完整网页正文。
- 外部网页读取失败不能导致整个研究任务失败。
- 所有生产代码必须由先失败的测试驱动。
- 本阶段不引入多 Agent、Checkpoint 或 Dashboard 改造。

---

### Task 1：确定性来源身份和重复来源合并

**文件：**

- Create: `src/evidencegraph_dr/source_identity.py`
- Create: `tests/test_source_identity.py`

**接口：**

- Produces: `canonicalize_url(url: str) -> str`
- Produces: `source_id_for_url(url: str, fallback_payload: str = "") -> str`
- Produces: `content_hash(text: str) -> str`
- Produces: `merge_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]`

- [ ] **Step 1：编写 URL 规范化和稳定 ID 的失败测试**

```python
from evidencegraph_dr.source_identity import canonicalize_url, source_id_for_url


def test_tracking_parameters_do_not_change_source_identity():
    first = "https://Example.com/report/?utm_source=newsletter&year=2026#summary"
    second = "https://example.com/report?year=2026"

    assert canonicalize_url(first) == "https://example.com/report?year=2026"
    assert source_id_for_url(first) == source_id_for_url(second)


def test_different_urls_receive_different_source_ids():
    assert source_id_for_url("https://example.com/a") != source_id_for_url("https://example.com/b")
```

- [ ] **Step 2：运行测试并确认因模块不存在而失败**

Run: `uv run pytest tests/test_source_identity.py -q`

Expected: FAIL，错误包含 `ModuleNotFoundError: evidencegraph_dr.source_identity`。

- [ ] **Step 3：实现 URL 规范化、ID 和内容哈希**

```python
from __future__ import annotations

import hashlib
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


TRACKING_QUERY_KEYS = {"fbclid", "gclid", "mc_cid", "mc_eid", "ref", "source"}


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
    return f"src-web-{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:12]}"


def content_hash(text: str) -> str:
    if not text.strip():
        return ""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
```

- [ ] **Step 4：运行测试并确认通过**

Run: `uv run pytest tests/test_source_identity.py -q`

Expected: PASS。

- [ ] **Step 5：编写重复来源合并的失败测试**

```python
from evidencegraph_dr.source_identity import merge_sources


def test_merge_sources_combines_queries_and_rounds_for_same_url():
    merged = merge_sources([
        {"url": "https://example.com/report?utm_source=a", "title": "Report", "snippet": "short", "search_query": "query a", "retrieval_round": "1"},
        {"url": "https://example.com/report", "title": "Report", "snippet": "longer evidence", "search_query": "query b", "retrieval_round": "2"},
    ])

    assert len(merged) == 1
    assert merged[0]["search_queries"] == ["query a", "query b"]
    assert merged[0]["retrieval_rounds"] == ["1", "2"]
    assert merged[0]["snippet"] == "longer evidence"
```

- [ ] **Step 6：运行测试并确认因行为缺失而失败**

Run: `uv run pytest tests/test_source_identity.py::test_merge_sources_combines_queries_and_rounds_for_same_url -q`

Expected: FAIL，错误表明 `merge_sources` 不存在或没有合并来源。

- [ ] **Step 7：实现重复来源合并**

```python
def merge_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for source in sources:
        item = dict(source)
        canonical_url = canonicalize_url(str(item.get("url", "")))
        source_id = source_id_for_url(canonical_url, repr(sorted(item.items())))
        item["source_id"] = source_id
        item["canonical_url"] = canonical_url
        item["search_queries"] = _ordered_values(item.pop("search_query", ""))
        item["retrieval_rounds"] = _ordered_values(item.pop("retrieval_round", ""))
        existing = merged.get(source_id)
        if existing is None:
            merged[source_id] = item
            continue
        existing["search_queries"] = _merge_values(existing["search_queries"], item["search_queries"])
        existing["retrieval_rounds"] = _merge_values(existing["retrieval_rounds"], item["retrieval_rounds"])
        for field in ("title", "snippet", "content"):
            if len(str(item.get(field, ""))) > len(str(existing.get(field, ""))):
                existing[field] = item[field]
    return list(merged.values())


def _ordered_values(value: Any) -> list[str]:
    text = str(value).strip()
    return [text] if text else []


def _merge_values(first: list[str], second: list[str]) -> list[str]:
    return list(dict.fromkeys([*first, *second]))
```

- [ ] **Step 8：运行来源身份测试并提交**

Run: `uv run pytest tests/test_source_identity.py -q`

Expected: PASS。

```bash
git add src/evidencegraph_dr/source_identity.py tests/test_source_identity.py
git commit -m "feat: add deterministic source identity"
```

---

### Task 2：Retriever 和来源质量接入稳定身份

**文件：**

- Modify: `src/evidencegraph_dr/agent_reach_retriever.py`
- Modify: `src/evidencegraph_dr/source_quality.py`
- Modify: `tests/test_agent_reach_retriever.py`
- Modify: `tests/test_source_selection.py`

**接口：**

- Consumes: `source_id_for_url`
- Produces: Agent-Reach 来源包含稳定 `source_id` 和 `canonical_url`
- Produces: 每条来源的 `quality.url` 必须等于当前来源的 `url`

- [ ] **Step 1：修改 Retriever 测试，要求稳定 ID**

```python
from evidencegraph_dr.source_identity import source_id_for_url

expected_url = "https://hellochinatech.com/p/china-ai-labor-market"
assert sources[0]["source_id"] == source_id_for_url(expected_url)
assert sources[0]["canonical_url"] == expected_url
assert sources[0]["content"] == ""
```

- [ ] **Step 2：运行测试并确认旧顺序编号导致失败**

Run: `uv run pytest tests/test_agent_reach_retriever.py::test_agent_reach_retriever_uses_mcporter_exa_output -q`

Expected: FAIL，实际 ID 为 `src-agent-reach-001`。

- [ ] **Step 3：让 Retriever 使用稳定身份**

```python
from evidencegraph_dr.source_identity import canonicalize_url, source_id_for_url

url = item["url"]
canonical_url = canonicalize_url(url)
return {
    "source_id": source_id_for_url(url),
    "title": item["title"],
    "url": url,
    "canonical_url": canonical_url,
    "snippet": item["snippet"],
    "content": "",
    "retriever": "agent_reach",
}
```

- [ ] **Step 4：编写质量信息不串线的失败测试**

```python
def test_quality_annotation_matches_each_source_url_even_when_ids_collide():
    sources = [
        {"source_id": "duplicate", "title": "Official", "url": "https://example.edu/report", "snippet": "report"},
        {"source_id": "duplicate", "title": "News", "url": "https://news.example.com/article", "snippet": "news"},
    ]

    selected, _ = select_sources(sources, max_sources=2)

    assert all(source["quality"]["url"] == source["url"] for source in selected)
```

- [ ] **Step 5：运行测试并确认通过 ID 建表会失败**

Run: `uv run pytest tests/test_source_selection.py::test_quality_annotation_matches_each_source_url_even_when_ids_collide -q`

Expected: FAIL，其中一条 `quality.url` 指向另一来源。

- [ ] **Step 6：直接为当前来源计算质量信息**

```python
def annotate_sources(sources: list[dict[str, str]]) -> list[dict[str, str]]:
    annotated = []
    for source in sources:
        enriched = dict(source)
        enriched["quality"] = _score_source(source)
        annotated.append(enriched)
    return annotated
```

- [ ] **Step 7：运行相关测试并提交**

Run: `uv run pytest tests/test_agent_reach_retriever.py tests/test_source_selection.py -q`

Expected: PASS。

```bash
git add src/evidencegraph_dr/agent_reach_retriever.py src/evidencegraph_dr/source_quality.py tests/test_agent_reach_retriever.py tests/test_source_selection.py
git commit -m "fix: keep source metadata aligned"
```

---

### Task 3：实现网页正文三级降级

**文件：**

- Modify: `src/evidencegraph_dr/web_extract.py`
- Create: `tests/test_web_extract.py`

**接口：**

- Produces: `PageReadResult(content: str, extraction_method: str, fetched_at: str)`
- Produces: `read_page(url: str, *, timeout: float = 12.0, max_chars: int = 20000, http_get=httpx.get) -> PageReadResult`

- [ ] **Step 1：编写 Jina Reader 成功的失败测试**

```python
from evidencegraph_dr.web_extract import read_page


class FakeResponse:
    def __init__(self, text: str, content_type: str = "text/plain"):
        self.text = text
        self.headers = {"content-type": content_type}

    def raise_for_status(self):
        return None


def test_read_page_prefers_jina_reader():
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return FakeResponse("# Full article\nVerified evidence")

    result = read_page("https://example.com/article", http_get=fake_get)

    assert calls == ["https://r.jina.ai/https://example.com/article"]
    assert result.extraction_method == "jina_reader"
    assert "Verified evidence" in result.content
```

- [ ] **Step 2：运行测试并确认 `read_page` 不存在**

Run: `uv run pytest tests/test_web_extract.py::test_read_page_prefers_jina_reader -q`

Expected: FAIL，错误包含 `ImportError`。

- [ ] **Step 3：实现 Reader 结果和 Jina 优先逻辑**

```python
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Callable


@dataclass(frozen=True)
class PageReadResult:
    content: str
    extraction_method: str
    fetched_at: str


def read_page(url: str, *, timeout: float = 12.0, max_chars: int = 20000, http_get: Callable = httpx.get) -> PageReadResult:
    fetched_at = datetime.now(UTC).isoformat()
    try:
        response = http_get(
            f"https://r.jina.ai/{url}",
            timeout=timeout,
            headers={"Accept": "text/plain"},
            follow_redirects=True,
        )
        response.raise_for_status()
        text = response.text.strip()
        if text:
            return PageReadResult(text[:max_chars], "jina_reader", fetched_at)
    except Exception:
        pass
    return _read_direct_html(url, timeout=timeout, max_chars=max_chars, http_get=http_get, fetched_at=fetched_at)
```

- [ ] **Step 4：编写直接 HTML 降级和全部失败测试**

```python
def test_read_page_falls_back_to_direct_html():
    responses = iter([
        RuntimeError("jina unavailable"),
        FakeResponse("<html><body><main>Direct article text</main></body></html>", "text/html"),
    ])

    def fake_get(url, **kwargs):
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    result = read_page("https://example.com/article", http_get=fake_get)
    assert result.extraction_method == "direct_html"
    assert result.content == "Direct article text"


def test_read_page_returns_unavailable_when_all_readers_fail():
    def fake_get(url, **kwargs):
        raise RuntimeError("offline")

    result = read_page("https://example.com/article", http_get=fake_get)
    assert result.content == ""
    assert result.extraction_method == "unavailable"
```

- [ ] **Step 5：运行测试并确认直接降级行为缺失**

Run: `uv run pytest tests/test_web_extract.py -q`

Expected: 至少一个直接 HTML 或 unavailable 测试失败。

- [ ] **Step 6：实现直接 HTML 降级**

```python
def _read_direct_html(url: str, *, timeout: float, max_chars: int, http_get: Callable, fetched_at: str) -> PageReadResult:
    try:
        response = http_get(
            url,
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 EvidenceGraphDeepResearch/0.1", "Accept": "text/html,application/xhtml+xml"},
        )
        response.raise_for_status()
        content_type = response.headers.get("content-type", "")
        if "text/html" not in content_type and "application/xhtml" not in content_type:
            return PageReadResult("", "unavailable", fetched_at)
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
            tag.decompose()
        text = re.sub(r"[ \t]{2,}", " ", re.sub(r"\n{3,}", "\n\n", soup.get_text("\n"))).strip()
        if text:
            return PageReadResult(text[:max_chars], "direct_html", fetched_at)
    except Exception:
        pass
    return PageReadResult("", "unavailable", fetched_at)
```

- [ ] **Step 7：运行网页读取测试并提交**

Run: `uv run pytest tests/test_web_extract.py -q`

Expected: PASS。

```bash
git add src/evidencegraph_dr/web_extract.py tests/test_web_extract.py
git commit -m "feat: add resilient page reader"
```

---

### Task 4：Pipeline 接入正文补全与元数据持久化

**文件：**

- Modify: `src/evidencegraph_dr/pipeline.py`
- Modify: `tests/test_pipeline.py`

**接口：**

- Consumes: `merge_sources`
- Consumes: `read_page` 和 `PageReadResult`
- Produces: `sources.json` 中包含 `canonical_url`、`content_hash`、`extraction_method`、`fetched_at`、`search_queries` 和 `retrieval_rounds`

- [ ] **Step 1：编写正文补全成功的失败测试**

```python
from evidencegraph_dr.web_extract import PageReadResult


def test_pipeline_enriches_selected_sources_before_evidence_generation(tmp_path):
    llm = FakeResearchLLM()

    def page_reader(url: str) -> PageReadResult:
        return PageReadResult("Official full page evidence " * 30, "jina_reader", "2026-07-11T00:00:00+00:00")

    run = EvidenceGraphPipeline(runs_dir=tmp_path, llm=llm, require_llm=True, page_reader=page_reader).run(
        query="研究当前计算机就业情况",
        retriever="demo",
        max_sources=2,
    )

    sources = json.loads(Path(run.output_paths["sources"]).read_text(encoding="utf-8"))
    assert sources[0]["extraction_method"] == "jina_reader"
    assert sources[0]["content_hash"]
    assert sources[0]["content"].startswith("Official full page evidence")
    assert any("Official full page evidence" in prompt for prompt in llm.calls)
```

- [ ] **Step 2：运行测试并确认构造参数不存在**

Run: `uv run pytest tests/test_pipeline.py::test_pipeline_enriches_selected_sources_before_evidence_generation -q`

Expected: FAIL，错误包含 `unexpected keyword argument 'page_reader'`。

- [ ] **Step 3：给 Pipeline 注入 Reader 并合并候选来源**

```python
from collections.abc import Callable
from evidencegraph_dr.source_identity import content_hash, merge_sources
from evidencegraph_dr.web_extract import PageReadResult, read_page


def __init__(..., page_reader: Callable[[str], PageReadResult] | None = None):
    ...
    self.page_reader = page_reader or read_page


def _retrieve_candidates(...):
    ...
    return merge_sources(candidates)
```

- [ ] **Step 4：实现入选来源正文补全**

```python
def _enrich_sources(self, sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched_sources = []
    for source in sources:
        enriched = dict(source)
        result = self.page_reader(source.get("url", ""))
        content = result.content.strip()
        method = result.extraction_method
        if not content:
            content = str(source.get("snippet", "")).strip()
            method = "search_snippet"
        enriched["content"] = content
        enriched["content_hash"] = content_hash(content)
        enriched["extraction_method"] = method
        enriched["fetched_at"] = result.fetched_at
        enriched_sources.append(enriched)
    return enriched_sources
```

在 `select_sources` 后调用：

```python
sources, source_quality = select_sources(candidate_sources, max_sources=max_sources)
sources = self._enrich_sources(sources)
```

- [ ] **Step 5：编写 Reader 失败后保留摘要的测试**

```python
def test_pipeline_falls_back_to_search_snippet_when_page_reader_fails(tmp_path):
    def page_reader(url: str) -> PageReadResult:
        return PageReadResult("", "unavailable", "2026-07-11T00:00:00+00:00")

    run = EvidenceGraphPipeline(runs_dir=tmp_path, disable_llm=True, page_reader=page_reader).run(
        query="fallback",
        retriever="demo",
        max_sources=1,
    )
    sources = json.loads(Path(run.output_paths["sources"]).read_text(encoding="utf-8"))
    assert sources[0]["content"] == sources[0]["snippet"]
    assert sources[0]["extraction_method"] == "search_snippet"
    assert sources[0]["content_hash"]
```

- [ ] **Step 6：运行 Pipeline 测试并确认通过**

Run: `uv run pytest tests/test_pipeline.py -q`

Expected: PASS。

- [ ] **Step 7：运行全量测试**

Run: `uv run pytest -q`

Expected: 全部 PASS，除现有 StarletteDeprecationWarning 外无新增 Warning。

- [ ] **Step 8：提交 Pipeline 集成**

```bash
git add src/evidencegraph_dr/pipeline.py tests/test_pipeline.py
git commit -m "feat: enrich selected sources with page content"
```

---

### Task 5：验证 Artifact 和文档描述

**文件：**

- Modify: `README.md`
- Modify: `tests/test_pipeline.py`

**接口：**

- Produces: README 准确描述 Exa 搜索、Jina Reader 正文读取和摘要降级。
- Produces: Artifact 测试验证新增来源元数据。

- [ ] **Step 1：扩展 Artifact 测试**

```python
assert sources[0]["canonical_url"]
assert sources[0]["content_hash"]
assert sources[0]["extraction_method"] in {"jina_reader", "direct_html", "search_snippet"}
assert isinstance(sources[0]["search_queries"], list)
assert isinstance(sources[0]["retrieval_rounds"], list)
```

- [ ] **Step 2：运行测试并确认所有字段已由前置任务提供**

Run: `uv run pytest tests/test_pipeline.py -q`

Expected: PASS。若失败，只修复字段接入，不扩大范围。

- [ ] **Step 3：更新 README**

在功能模块中明确写明：

```markdown
- **来源身份与去重**：按规范化 URL 生成稳定来源 ID，合并多 Query 命中的同一网页，并保留发现该来源的 Query 和轮次。
- **网页正文读取**：入选来源优先通过 Jina Reader 获取正文，失败时降级为直接 HTML 提取，最终保留搜索摘要。
```

- [ ] **Step 4：执行最终验证**

Run: `uv run pytest -q`

Expected: 全部 PASS。

Run: `git diff --check`

Expected: 无输出，退出码为 0。

- [ ] **Step 5：提交文档与最终测试**

```bash
git add README.md tests/test_pipeline.py
git commit -m "docs: describe reliable source retrieval"
```
