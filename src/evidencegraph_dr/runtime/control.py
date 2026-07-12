from __future__ import annotations

import os
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel


class RunControl(BaseModel):
    pause_requested: bool = False
    cancel_requested: bool = False


_PATH_LOCKS: dict[Path, threading.RLock] = {}
_PATH_LOCKS_GUARD = threading.Lock()


def _path_lock(path: Path) -> threading.RLock:
    resolved_path = path.resolve()
    with _PATH_LOCKS_GUARD:
        return _PATH_LOCKS.setdefault(resolved_path, threading.RLock())


class RunControlStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = _path_lock(self.path)

    def read(self) -> RunControl:
        with self._lock:
            if not self.path.exists():
                return RunControl()
            return RunControl.model_validate_json(self.path.read_text(encoding="utf-8"))

    def request_pause(self) -> RunControl:
        return self._update(
            lambda control: control.model_copy(update={"pause_requested": True})
        )

    def request_cancel(self) -> RunControl:
        return self._update(
            lambda control: control.model_copy(update={"cancel_requested": True})
        )

    def clear_pause(self) -> RunControl:
        return self._update(
            lambda control: control.model_copy(update={"pause_requested": False})
        )

    def _update(self, update: Callable[[RunControl], RunControl]) -> RunControl:
        with self._lock:
            return self._write(update(self.read()))

    def _write(self, control: RunControl) -> RunControl:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary_path = Path(stream.name)
                stream.write(control.model_dump_json(indent=2))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, self.path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return control
