import json

from evidencegraph_dr.benchmark import run_benchmark


def test_run_benchmark_executes_dataset_and_writes_summary(tmp_path):
    dataset = tmp_path / "mini.jsonl"
    dataset.write_text(
        "\n".join(
            [
                json.dumps({"query": "问题 A"}, ensure_ascii=False),
                json.dumps({"query": "问题 B"}, ensure_ascii=False),
            ]
        ),
        encoding="utf-8",
    )

    summary = run_benchmark(dataset_path=dataset, runs_dir=tmp_path / "runs", retriever="demo", max_sources=2)

    assert summary["case_count"] == 2
    assert summary["completed_count"] == 2
    assert summary["avg_claim_support_ratio"] == 1.0
    assert summary["avg_source_quality"] > 0
    assert (tmp_path / "runs" / "benchmark_summary.json").exists()
