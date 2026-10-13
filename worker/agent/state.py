"""Per-task persistence under runs/<task_id>/:

  state.json   full TaskState, rewritten atomically (temp file + rename) after every transition
  trace.jsonl  append-only event log: what was done, with which arguments, what came back, how long
  report.md    human-readable outcome with verification evidence
  llm/         raw model requests and replies, one file per call
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from worker.schemas import TaskState

_SECRET = re.compile(r"api[_-]?key|token|secret|password|authorization", re.I)
MAX_STR, MAX_ITEMS = 300, 25


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _patiently(action: Callable[[], Any], tries: int = 20) -> Any:
    """On Windows a file another process (e.g. the web page's poll) has open cannot be replaced, and a
    file being replaced cannot be opened: both raise PermissionError for a moment. Retry briefly."""
    for attempt in range(tries):
        try:
            return action()
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(0.025)


def compact(value: Any) -> Any:
    """Redact secrets and truncate large values so traces stay small and safe to share."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    if isinstance(value, dict):
        return {k: "***" if _SECRET.search(str(k)) else compact(v) for k, v in list(value.items())[:MAX_ITEMS]}
    if isinstance(value, list | tuple):
        items = [compact(v) for v in value[:MAX_ITEMS]]
        return items + [f"... (+{len(value) - MAX_ITEMS} more)"] if len(value) > MAX_ITEMS else items
    if isinstance(value, str) and len(value) > MAX_STR:
        return value[:MAX_STR] + f"... (+{len(value) - MAX_STR} chars)"
    return value


class Trace:
    def __init__(self, path: Path, sink: Callable[[dict], None] | None = None):
        self.path = path
        self.sink = sink

    def emit(self, event: str, **fields: Any) -> None:
        record = {"ts": now_iso(), "event": event, **compact(fields)}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
        if self.sink:
            with contextlib.suppress(Exception):  # a display problem must never break a task
                self.sink(record)


class RunStore:
    def __init__(self, runs_dir: Path):
        self.runs_dir = runs_dir
        runs_dir.mkdir(parents=True, exist_ok=True)

    def new_task_id(self) -> str:
        """Sortable by creation time (millisecond resolution), so 'last' is the newest task."""
        now = datetime.now()
        return f"{now:%Y%m%d-%H%M%S}{now.microsecond // 1000:03d}-{secrets.token_hex(2)}"

    def resolve(self, task_id: str) -> str:
        """Accepts a full id, 'last', or a unique prefix."""
        ids = sorted(p.name for p in self.runs_dir.iterdir() if p.is_dir())
        if task_id == "last" and ids:
            return ids[-1]
        if task_id in ids:
            return task_id
        matches = [i for i in ids if i.startswith(task_id)]
        if len(matches) == 1:
            return matches[0]
        raise KeyError(f"no unique task matches {task_id!r}" + (f" ({len(matches)} matches)" if matches else ""))

    def dir(self, task_id: str) -> Path:
        d = self.runs_dir / task_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save(self, state: TaskState) -> None:
        path = self.dir(state.task_id) / "state.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        _patiently(lambda: os.replace(tmp, path))

    def load(self, task_id: str) -> TaskState:
        tid = self.resolve(task_id)
        path = self.runs_dir / tid / "state.json"
        return TaskState.model_validate_json(_patiently(lambda: path.read_text(encoding="utf-8")))

    def recent(self, n: int = 10) -> list[TaskState]:
        ids = sorted((p.name for p in self.runs_dir.iterdir() if (p / "state.json").exists()), reverse=True)
        return [self.load(i) for i in ids[:n]]

    def trace(self, task_id: str, sink: Callable[[dict], None] | None = None) -> Trace:
        return Trace(self.dir(task_id) / "trace.jsonl", sink)

    def read_trace(self, task_id: str) -> list[dict]:
        path = self.runs_dir / self.resolve(task_id) / "trace.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
