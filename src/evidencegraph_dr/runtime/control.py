from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel


class RunControl(BaseModel):
    pause_requested: bool = False
    cancel_requested: bool = False


class RunControlStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def read(self) -> RunControl:
        if not self.path.exists():
            return RunControl()
        return RunControl.model_validate_json(self.path.read_text(encoding="utf-8"))

    def request_pause(self) -> RunControl:
        return self._write(self.read().model_copy(update={"pause_requested": True}))

    def request_cancel(self) -> RunControl:
        return self._write(self.read().model_copy(update={"cancel_requested": True}))

    def clear_pause(self) -> RunControl:
        return self._write(self.read().model_copy(update={"pause_requested": False}))

    def _write(self, control: RunControl) -> RunControl:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(control.model_dump_json(indent=2), encoding="utf-8")
        return control
