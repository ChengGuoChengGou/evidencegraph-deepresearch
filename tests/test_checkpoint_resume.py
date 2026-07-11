import operator
import sqlite3
from typing import Annotated, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph

from evidencegraph_dr.runtime.checkpoint import checkpoint_context, graph_config


class RecoveryState(TypedDict, total=False):
    completed_nodes: Annotated[list[str], operator.add]


def test_sqlite_checkpoint_resumes_at_failed_node(tmp_path):
    checkpoint_path = tmp_path / "checkpoint.sqlite"
    call_counts = {"first": 0, "second": 0}

    def build_graph(checkpointer):
        def first(_state):
            call_counts["first"] += 1
            return {"completed_nodes": ["first"]}

        def second(_state):
            call_counts["second"] += 1
            if call_counts["second"] == 1:
                raise RuntimeError("fail once")
            return {"completed_nodes": ["second"]}

        builder = StateGraph(RecoveryState)
        builder.add_node("first", first)
        builder.add_node("second", second)
        builder.add_edge(START, "first")
        builder.add_edge("first", "second")
        builder.add_edge("second", END)
        return builder.compile(checkpointer=checkpointer)

    config = graph_config("run-1")
    with checkpoint_context(checkpoint_path) as checkpointer:
        graph = build_graph(checkpointer)
        with pytest.raises(RuntimeError, match="fail once"):
            graph.invoke({"completed_nodes": []}, config)

    with checkpoint_context(checkpoint_path) as checkpointer:
        graph = build_graph(checkpointer)
        final_state = graph.invoke(None, config)

    assert final_state["completed_nodes"] == ["first", "second"]
    assert call_counts["first"] == 1
    assert call_counts["second"] == 2


def test_graph_config_uses_run_id_as_thread_id():
    assert graph_config("run-1") == {"configurable": {"thread_id": "run-1"}}


def test_checkpoint_context_closes_sqlite_connection(tmp_path):
    with checkpoint_context(tmp_path / "checkpoint.sqlite") as checkpointer:
        connection = checkpointer.conn

    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        connection.execute("SELECT 1")
