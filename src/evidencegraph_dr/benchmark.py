from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

from evidencegraph_dr.pipeline import EvidenceGraphPipeline
from evidencegraph_dr.storage import read_json, write_json


def run_benchmark(
    *,
    dataset_path: Path,
    runs_dir: Path,
    retriever: str = "demo",
    max_sources: int = 3,
) -> dict[str, Any]:
    cases = _read_cases(dataset_path)
    pipeline = EvidenceGraphPipeline(runs_dir=runs_dir, require_llm=retriever != "demo", disable_llm=retriever == "demo")
    results = []
    for index, case in enumerate(cases, start=1):
        query = str(case["query"])
        try:
            run = pipeline.run(query=query, retriever=retriever, max_sources=max_sources)
            eval_result = read_json(run.output_paths["eval"])
            results.append(
                {
                    "case_id": case.get("id", f"case-{index:03d}"),
                    "query": query,
                    "run_id": run.run_id,
                    "status": run.status,
                    "judge_score": eval_result.get("judge_eval", {}).get("overall_score", 0.0),
                    "claim_support_ratio": eval_result.get("basic_metrics", {}).get("claim_support_ratio", 0.0),
                    "source_quality": eval_result.get("source_quality", {}).get("avg_source_quality", 0.0),
                }
            )
        except Exception as exc:
            results.append({"case_id": case.get("id", f"case-{index:03d}"), "query": query, "status": "failed", "error": str(exc)})

    completed = [result for result in results if result["status"] == "completed"]
    summary = {
        "case_count": len(results),
        "completed_count": len(completed),
        "failed_count": len(results) - len(completed),
        "avg_judge_score": _avg(result.get("judge_score", 0.0) for result in completed),
        "avg_claim_support_ratio": _avg(result.get("claim_support_ratio", 0.0) for result in completed),
        "avg_source_quality": _avg(result.get("source_quality", 0.0) for result in completed),
        "results": results,
    }
    write_json(runs_dir / "benchmark_summary.json", summary)
    return summary


def _read_cases(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _avg(values) -> float:
    values = list(values)
    return round(mean(values), 4) if values else 0.0
