from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Literal

from evidencegraph_dr.models import ResearchRun, TraceEvent, utc_now
from evidencegraph_dr.runtime.control import RunControl, RunControlStore


class RunStore:
    def __init__(self, runs_dir: Path):
        self.runs_dir = runs_dir
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def save(self, run: ResearchRun) -> ResearchRun:
        with _run_lock(Path(run.output_paths["state"])):
            return self._save_unlocked(run)

    def update_status(self, run: ResearchRun, status: str) -> ResearchRun:
        state_path = Path(run.output_paths["state"])
        with _run_lock(state_path):
            current = self._get_unlocked(state_path) if state_path.exists() else run
            updated = current.model_copy(update={"status": status, "updated_at": utc_now()})
            return self._save_unlocked(updated)

    def ensure_output_paths(
        self,
        run_id: str,
        output_paths: dict[str, str],
    ) -> ResearchRun:
        state_path = self.runs_dir / run_id / "run_state.json"
        with _run_lock(state_path):
            current = self._get_unlocked(state_path)
            merged_paths = {**output_paths, **current.output_paths}
            if merged_paths == current.output_paths:
                self._ensure_control_unlocked(current)
                return current
            return self._save_unlocked(
                current.model_copy(
                    update={"output_paths": merged_paths, "updated_at": utc_now()}
                )
            )

    def transition_status(
        self,
        run_id: str,
        status: str,
        *,
        from_statuses: set[str],
    ) -> tuple[ResearchRun, bool, str]:
        state_path = self.runs_dir / run_id / "run_state.json"
        with _run_lock(state_path):
            current = self._get_unlocked(state_path)
            previous_status = current.status
            if previous_status not in from_statuses:
                return current, False, previous_status
            updated = current.model_copy(update={"status": status, "updated_at": utc_now()})
            return self._save_unlocked(updated), True, previous_status

    def claim_resume(
        self,
        run_id: str,
        *,
        output_paths: dict[str, str] | None = None,
    ) -> tuple[ResearchRun, bool, str]:
        state_path = self.runs_dir / run_id / "run_state.json"
        with _run_lock(state_path):
            current = self._get_unlocked(state_path)
            previous_status = current.status
            if previous_status not in {"paused", "failed"}:
                return current, False, previous_status
            if output_paths:
                merged_paths = {**output_paths, **current.output_paths}
                if merged_paths != current.output_paths:
                    current = self._save_unlocked(
                        current.model_copy(update={"output_paths": merged_paths})
                    )
            RunControlStore(current.output_paths["control"]).clear_pause()
            updated = current.model_copy(
                update={"status": "resume_requested", "updated_at": utc_now()}
            )
            return self._save_unlocked(updated), True, previous_status

    def claim_control(
        self,
        run_id: str,
        status: str,
        *,
        from_statuses: set[str],
        request: Literal["pause", "cancel"],
    ) -> tuple[ResearchRun, bool, str]:
        state_path = self.runs_dir / run_id / "run_state.json"
        with _run_lock(state_path):
            current = self._get_unlocked(state_path)
            previous_status = current.status
            if previous_status not in from_statuses:
                return current, False, previous_status
            control_store = RunControlStore(current.output_paths["control"])
            if request == "pause":
                control_store.request_pause()
            else:
                control_store.request_cancel()
            updated = current.model_copy(update={"status": status, "updated_at": utc_now()})
            return self._save_unlocked(updated), True, previous_status

    def get(self, run_id: str) -> ResearchRun:
        state_path = self.runs_dir / run_id / "run_state.json"
        with _run_lock(state_path):
            return self._get_unlocked(state_path)

    def list(self) -> list[ResearchRun]:
        return [
            self.get(path.parent.name)
            for path in sorted(self.runs_dir.glob("*/run_state.json"))
        ]

    def _save_unlocked(self, run: ResearchRun) -> ResearchRun:
        Path(run.output_paths["state"]).write_text(
            run.model_dump_json(indent=2),
            encoding="utf-8",
        )
        self._ensure_control_unlocked(run)
        return run

    @staticmethod
    def _ensure_control_unlocked(run: ResearchRun) -> None:
        if control_value := run.output_paths.get("control"):
            control_path = Path(control_value)
            if not control_path.exists():
                control_path.write_text(RunControl().model_dump_json(indent=2), encoding="utf-8")

    @staticmethod
    def _get_unlocked(state_path: Path) -> ResearchRun:
        return ResearchRun.model_validate_json(state_path.read_text(encoding="utf-8"))


class TraceWriter:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = _trace_lock(self.path)

    def append(self, event: TraceEvent) -> None:
        line = event.model_dump_json() + "\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line)


_TRACE_LOCKS: dict[Path, threading.Lock] = {}
_TRACE_LOCKS_GUARD = threading.Lock()


def _trace_lock(path: Path) -> threading.Lock:
    resolved = path.resolve()
    with _TRACE_LOCKS_GUARD:
        return _TRACE_LOCKS.setdefault(resolved, threading.Lock())


_RUN_LOCKS: dict[Path, threading.RLock] = {}
_RUN_LOCKS_GUARD = threading.Lock()


def _run_lock(path: Path) -> threading.RLock:
    resolved = path.resolve()
    with _RUN_LOCKS_GUARD:
        return _RUN_LOCKS.setdefault(resolved, threading.RLock())


def write_json(path: str | Path, payload: Any) -> None:
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_trace(path: str | Path) -> list[dict[str, Any]]:
    trace_path = Path(path)
    with _trace_lock(trace_path):
        if not trace_path.exists():
            return []
        return [
            json.loads(line)
            for line in trace_path.read_text(encoding="utf-8").splitlines()
            if line
        ]
