import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from evidencegraph_dr.models import TraceEvent
import evidencegraph_dr.storage as storage_module
from evidencegraph_dr.runtime.model import ModelSettings, build_chat_model
from evidencegraph_dr.runtime.tools import RuntimeTools
from evidencegraph_dr.storage import TraceWriter, read_trace
from evidencegraph_dr.web_extract import PageReadResult


def test_model_settings_reads_openai_compatible_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")

    settings = ModelSettings.from_env()

    assert settings == ModelSettings(
        api_key="test-key",
        base_url="https://example.test/v1",
        model="test-model",
    )


def test_build_chat_model_uses_openai_compatible_settings():
    model = build_chat_model(
        ModelSettings(api_key="test-key", base_url="https://example.test/v1", model="test-model")
    )

    assert model.model_name == "test-model"
    assert str(model.openai_api_base).rstrip("/") == "https://example.test/v1"


def test_build_chat_model_requires_api_key_and_model():
    with pytest.raises(
        RuntimeError,
        match="LangGraph 真实研究模式需要 OPENAI_API_KEY 和 OPENAI_MODEL。",
    ):
        build_chat_model(ModelSettings(api_key="", base_url="", model=""))


def test_search_tool_adds_research_unit_provenance():
    def fake_retrieve(query, retriever, max_sources):
        return [{"title": "A", "url": "https://example.com/a", "snippet": query, "retriever": retriever}]

    tools = RuntimeTools(retrieve=fake_retrieve, page_reader=lambda url: None)

    result = asyncio.run(tools.search("query", 2, "unit-1"))

    assert result[0]["source_id"].startswith("src-web-")
    assert result[0]["research_unit_ids"] == ["unit-1"]
    assert result[0]["search_queries"] == ["query"]
    assert result[0]["retrieval_rounds"] == ["1"]


def test_read_tool_returns_serializable_page_result():
    tools = RuntimeTools(
        retrieve=lambda query, retriever, max_sources: [],
        page_reader=lambda url: PageReadResult("evidence", "jina_reader", "2026-07-11T00:00:00+00:00"),
        url_validator=lambda url: None,
    )

    result = asyncio.run(tools.read("https://example.com/a"))

    assert result == {
        "content": "evidence",
        "extraction_method": "jina_reader",
        "fetched_at": "2026-07-11T00:00:00+00:00",
    }


def test_search_tool_yields_to_the_event_loop_while_retrieving():
    events: list[str] = []
    started = threading.Event()
    release_blocker = threading.Event()

    def blocking_retrieve(query, retriever, max_sources):
        started.set()
        release_blocker.wait(timeout=1)
        events.append("blocking_done")
        return []

    tools = RuntimeTools(retrieve=blocking_retrieve, page_reader=lambda url: None)

    asyncio.run(_run_with_ticker(tools.search("query", 1, "unit-1"), events, started, release_blocker))

    assert events == ["ticker", "blocking_done"]


def test_read_tool_yields_to_the_event_loop_while_reading():
    events: list[str] = []
    started = threading.Event()
    release_blocker = threading.Event()

    def blocking_reader(url):
        started.set()
        release_blocker.wait(timeout=1)
        events.append("blocking_done")
        return PageReadResult("evidence", "jina_reader", "2026-07-11T00:00:00+00:00")

    tools = RuntimeTools(
        retrieve=lambda query, retriever, max_sources: [],
        page_reader=blocking_reader,
        url_validator=lambda url: None,
    )

    asyncio.run(_run_with_ticker(tools.read("https://example.com/a"), events, started, release_blocker))

    assert events == ["ticker", "blocking_done"]


def test_read_tool_yields_while_validating_url():
    events: list[str] = []
    started = threading.Event()
    release_blocker = threading.Event()

    def blocking_validator(url):
        started.set()
        release_blocker.wait(timeout=1)
        events.append("validation_done")

    tools = RuntimeTools(
        retrieve=lambda query, retriever, max_sources: [],
        page_reader=lambda url: PageReadResult("evidence", "test", "now"),
        url_validator=blocking_validator,
    )

    asyncio.run(_run_with_ticker(tools.read("https://example.com/a"), events, started, release_blocker))

    assert events == ["ticker", "validation_done"]


async def _run_with_ticker(operation, events, started, release_blocker):
    async def ticker():
        while not started.is_set():
            await asyncio.sleep(0)
        events.append("ticker")
        release_blocker.set()

    await asyncio.gather(operation, ticker())


def test_trace_event_new_runtime_fields_are_optional_for_legacy_json():
    event = TraceEvent.model_validate(
        {
            "run_id": "run-1",
            "phase": "legacy",
            "event_type": "legacy_event",
            "message": "legacy",
        }
    )

    assert event.agent_id is None
    assert event.span_id is None
    assert event.parent_span_id is None
    assert event.status is None
    assert event.duration_ms is None


def test_trace_writer_keeps_parallel_events_as_complete_json_lines(tmp_path):
    path = tmp_path / "trace.jsonl"
    writers = [TraceWriter(path) for _ in range(8)]

    def append(index):
        writers[index % len(writers)].append(
            TraceEvent(
                run_id="run-1",
                phase="tool",
                event_type="tool_started",
                message=f"tool-{index}",
            )
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(append, range(100)))

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 100
    assert all(json.loads(line)["event_type"] == "tool_started" for line in lines)
    assert len(read_trace(path)) == 100


def test_read_trace_waits_for_in_progress_writer_line(tmp_path, monkeypatch):
    path = tmp_path / "trace.jsonl"
    TraceWriter(path).append(
        TraceEvent(
            run_id="run-1",
            phase="tool",
            event_type="tool_started",
            message="first",
        )
    )
    lock = storage_module._trace_lock(path)
    attempted = threading.Event()
    original_trace_lock = storage_module._trace_lock

    class LockProbe:
        def __enter__(self):
            attempted.set()
            lock.acquire()
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            lock.release()

    def probed_trace_lock(candidate):
        if Path(candidate).resolve() == path.resolve():
            return LockProbe()
        return original_trace_lock(candidate)

    monkeypatch.setattr(storage_module, "_trace_lock", probed_trace_lock)

    with ThreadPoolExecutor(max_workers=1) as executor:
        lock.acquire()
        try:
            with path.open("a", encoding="utf-8") as handle:
                handle.write('{"run_id":"run-2"')
                handle.flush()
                reader = executor.submit(read_trace, path)
                assert attempted.wait(timeout=2) is True
                assert reader.done() is False
                handle.write(
                    ',"phase":"tool","event_type":"tool_completed",'
                    '"message":"second"}\n'
                )
        finally:
            lock.release()

        events = reader.result(timeout=2)

    assert [event["run_id"] for event in events] == ["run-1", "run-2"]
