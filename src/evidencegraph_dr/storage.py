from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evidencegraph_dr.models import ResearchRun, TraceEvent, utc_now
from evidencegraph_dr.runtime.control import RunControl


class RunStore:
    def __init__(self, runs_dir: Path):
        self.runs_dir = runs_dir
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def save(self, run: ResearchRun) -> ResearchRun:
        Path(run.output_paths["state"]).write_text(run.model_dump_json(indent=2), encoding="utf-8")
        if control_value := run.output_paths.get("control"):
            control_path = Path(control_value)
            if not control_path.exists():
                control_path.write_text(RunControl().model_dump_json(indent=2), encoding="utf-8")
        return run

    def update_status(self, run: ResearchRun, status: str) -> ResearchRun:
        updated = run.model_copy(update={"status": status, "updated_at": utc_now()})
        return self.save(updated)

    def get(self, run_id: str) -> ResearchRun:
        return ResearchRun.model_validate_json((self.runs_dir / run_id / "run_state.json").read_text(encoding="utf-8"))

    def list(self) -> list[ResearchRun]:
        return [
            ResearchRun.model_validate_json(path.read_text(encoding="utf-8"))
            for path in sorted(self.runs_dir.glob("*/run_state.json"))
        ]


class TraceWriter:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, event: TraceEvent) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(event.model_dump_json() + "\n")


def write_json(path: str | Path, payload: Any) -> None:
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_trace(path: str | Path) -> list[dict[str, Any]]:
    trace_path = Path(path)
    if not trace_path.exists():
        return []
    return [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line]
