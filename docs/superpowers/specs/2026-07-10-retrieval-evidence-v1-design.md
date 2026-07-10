# Retrieval and Evidence V1 Design

## Goal

Make every selected source uniquely identifiable, backed by real page content when available, and safe to cite across multiple search queries.

This phase deliberately does not replace the orchestration pipeline with the full multi-agent LangGraph runtime. It prepares trustworthy retrieval data for that later phase.

## Current Problems

- Every Exa search call restarts source numbering at `001`, so different URLs can share one `source_id`.
- Source quality annotations are joined by `source_id`, which can attach one page's quality metadata to another page.
- Search snippets are stored as page content.
- `web_extract.py` exists but is not called by the research pipeline.
- Citation identifiers are therefore ambiguous and cannot reliably point back to one source.

## Considered Approaches

### A. Minimal patch

Generate a random UUID for each search result and call the existing page extraction function.

Advantages: very small change.

Disadvantages: duplicate URLs receive different identities, citations are not deterministic, and source data remains spread across unvalidated dictionaries.

### B. Focused source module

Introduce deterministic source identity and a page-reader interface, then enrich selected sources before evidence extraction.

Advantages: fixes the current correctness bug, creates a reusable retrieval seam, keeps the codebase small, and supports test doubles without network access.

Disadvantages: requires coordinated changes across retriever, source selection, pipeline, and tests.

### C. Full research-runtime replacement

Move immediately to the latest Open Deep Research graph and rebuild retrieval inside it.

Advantages: reaches the long-term architecture sooner.

Disadvantages: mixes retrieval correctness, orchestration, persistence, and multi-agent behavior in one risky change. Failures would be hard to localize.

## Decision

Use approach B. Complete source correctness first, then use the same source interface from the later LangGraph runtime.

## Source Identity

Add a source utility module responsible for:

- Canonicalizing URLs by normalizing scheme/host, removing fragments, removing common tracking query parameters, and sorting remaining query parameters.
- Producing a deterministic `source_id` from the canonical URL using a short SHA-256 digest.
- Calculating a content hash after successful page extraction.
- Merging duplicate search results while retaining all search queries and retrieval rounds that discovered the source.

The invariant is: one canonical URL has one stable `source_id` within and across runs.

## Page Reading

The page-reader interface accepts a URL and returns extracted text plus extraction metadata.

The default implementation uses this ordered fallback:

1. Jina Reader at `https://r.jina.ai/<original-url>`.
2. Direct HTTP retrieval and BeautifulSoup extraction.
3. Existing search snippet when both readers fail.

Each selected source records:

- `canonical_url`
- `content`
- `content_hash`
- `extraction_method`: `jina_reader`, `direct_html`, or `search_snippet`
- `fetched_at`
- `search_queries`
- `retrieval_rounds`

Jina and direct HTTP failures are recoverable and must not fail the entire research run when a search snippet exists.

## Pipeline Data Flow

```text
research brief
-> search each query
-> assign deterministic identity
-> merge duplicates by canonical URL
-> source quality selection
-> read full content for selected sources
-> context compression
-> evidence extraction
-> report and evaluation
```

Only selected sources are fully read, limiting latency and external requests.

## Module Changes

- `source_identity.py`: URL canonicalization, deterministic IDs, content hashes, duplicate merging.
- `web_extract.py`: page-reader result and Jina/direct fallback implementation.
- `agent_reach_retriever.py`: assign deterministic source IDs instead of per-call counters.
- `source_quality.py`: annotate each source directly rather than joining annotations through a collision-prone ID map.
- `pipeline.py`: merge candidates and enrich selected sources before compression and evidence extraction.

The Pipeline receives the page reader through constructor injection. Production uses the default reader; tests use a deterministic local adapter.

## Error Handling

- Invalid or empty URLs receive a deterministic fallback identity based on the source payload.
- Reader timeouts and non-success responses fall through to the next adapter.
- Empty page text falls back to the search snippet.
- A source without page text or snippet is discarded by quality selection.
- Existing run artifacts remain JSON-compatible.

## Test Strategy

Tests are written before production changes and must initially fail for the intended reason.

Required tests:

1. Two query rounds returning different URLs never share a `source_id`.
2. The same URL with tracking parameters merges into one source.
3. Quality metadata always describes the source URL it is attached to.
4. A successful page reader replaces the search snippet with real content and records a content hash.
5. Reader failure preserves the snippet and marks `search_snippet` fallback.
6. Pipeline evidence prompts receive enriched page content.
7. Existing API and artifact tests remain green.

## Completion Criteria

- No duplicate `source_id` values point to different canonical URLs.
- No source contains quality metadata for a different URL.
- Selected sources attempt full-page extraction before evidence generation.
- Extraction method and content hash are persisted in `sources.json`.
- All existing and new tests pass.

## Deferred Work

- Supervisor and Researcher LangGraph subgraphs.
- SQLite/Postgres checkpointing, resume, cancel, and retry.
- Multi-claim evidence graph and semantic citation evaluation.
- Streaming Dashboard and rendered Markdown citations.
