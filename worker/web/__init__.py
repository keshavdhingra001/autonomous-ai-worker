"""A small web page for the worker: start tasks, answer its questions and approvals, read reports.

    worker serve                  # http://127.0.0.1:8800/

The page is a thin layer over the same `Worker`, run store and rules as the CLI: everything it does
goes through Worker.create / advance / answer / resume, and the CLI keeps working side by side
(`worker status`, `worker answer`, ... see the same tasks). Tasks run in background threads, so the
page can show their progress; each task runs in at most one thread at a time.

Whoever can open the page can approve writes to the company app. It therefore listens on
127.0.0.1 and only answers requests addressed to 127.0.0.1 or localhost, which also keeps other web
pages from reaching it through DNS rebinding.
"""

from __future__ import annotations

import html
import re
import threading
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from rich.text import Text
from starlette.middleware.trustedhost import TrustedHostMiddleware

from worker.agent.executor import Worker, match_option
from worker.agent.state import RunStore
from worker.cli import event_line
from worker.config import Config
from worker.schemas import FinalStatus, TaskState

LOCAL_HOSTS = ("127.0.0.1", "localhost")
PAGE = Path(__file__).with_name("index.html")


class Busy(Exception):
    pass


class NewTask(BaseModel):
    request: str
    rules_only: bool = False


class AnswerIn(BaseModel):
    answer: str


class Runner:
    """Runs task work in background threads and remembers which tasks are busy."""

    def __init__(self, cfg: Config, llm):
        self.cfg = cfg
        self.llm = llm
        self.store = RunStore(cfg.paths.runs_dir)
        self.running: set[str] = set()
        self.errors: dict[str, str] = {}
        self.rules_only: set[str] = set()  # tasks started without models in this server
        self._lock = threading.Lock()

    def worker(self, task_id: str | None = None, rules_only: bool = False) -> Worker:
        no_models = rules_only or task_id in self.rules_only
        return Worker(self.cfg, llm=None if no_models else self.llm, store=self.store)

    def launch(self, task_id: str, work) -> None:
        with self._lock:
            if task_id in self.running:
                raise Busy(f"task {task_id} is already running")
            self.running.add(task_id)
            self.errors.pop(task_id, None)

        def body() -> None:
            try:
                work()
            except Exception as exc:  # e.g. an answer that raced another one; the task itself is saved
                self.errors[task_id] = f"{type(exc).__name__}: {exc}"
            finally:
                with self._lock:
                    self.running.discard(task_id)

        threading.Thread(target=body, name=f"task-{task_id}", daemon=True).start()

    def wait(self, task_id: str, timeout: float) -> None:
        """For tests: block until the task's thread is done."""
        for thread in threading.enumerate():
            if thread.name == f"task-{task_id}":
                thread.join(timeout)


def create_app(cfg: Config, *, llm=None, hosts: tuple[str, ...] | list[str] = LOCAL_HOSTS) -> FastAPI:
    runner = Runner(cfg, llm)
    app = FastAPI(title="Autonomous AI Worker", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(hosts))
    app.state.runner = runner
    page = PAGE.read_text(encoding="utf-8")

    @app.exception_handler(KeyError)
    def _not_found(request: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse({"detail": str(exc.args[0] if exc.args else exc)}, status_code=404)

    @app.exception_handler(ValueError)
    def _bad_request(request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(Busy)
    def _busy(request: Request, exc: Busy) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return page

    @app.get("/api/overview")
    def overview() -> dict:
        providers = [] if llm is None else [
            {"name": p.name, "model": p.model, "local": p.local} for p in llm.providers]
        return {"app_url": cfg.app.base_url, "prefer": cfg.llm.prefer, "providers": providers,
                "planning": "template" if llm is None else llm.planning, "critic": cfg.llm.critic_enabled}

    @app.get("/api/tasks")
    def tasks(limit: int = 30) -> list[dict]:
        return [_summary(s, runner) for s in runner.store.recent(max(1, min(limit, 200)))]

    @app.post("/api/tasks", status_code=202)
    def start(body: NewTask) -> dict:
        worker = runner.worker(rules_only=body.rules_only)
        state = worker.create(body.request)
        if body.rules_only:
            runner.rules_only.add(state.task_id)
        runner.launch(state.task_id, lambda: worker.advance(state))
        return {"task_id": state.task_id}

    @app.get("/api/tasks/{task_id}")
    def task(task_id: str) -> dict:
        return _detail(runner.store.load(task_id), runner)

    @app.post("/api/tasks/{task_id}/answer", status_code=202)
    def answer(task_id: str, body: AnswerIn) -> dict:
        state = runner.store.load(task_id)
        if state.task_id in runner.running:
            raise Busy(f"task {state.task_id} is still running")
        _check_answer(state, body.answer)
        worker = runner.worker(state.task_id)
        runner.launch(state.task_id, lambda: worker.answer(state.task_id, body.answer))
        return {"task_id": state.task_id}

    @app.post("/api/tasks/{task_id}/resume", status_code=202)
    def resume(task_id: str) -> dict:
        state = runner.store.load(task_id)
        if state.status is not None:
            raise ValueError(f"task {state.task_id} is not interrupted (status: {state.status.value})")
        worker = runner.worker(state.task_id)
        runner.launch(state.task_id, lambda: worker.resume(state.task_id))
        return {"task_id": state.task_id}

    @app.get("/api/tasks/{task_id}/trace")
    def trace(task_id: str) -> list[dict]:
        return runner.store.read_trace(task_id)

    return app


def _check_answer(state: TaskState, text: str) -> None:
    """The same checks Worker.answer makes, before a thread is started, so the page gets them as a 400."""
    pending = state.pending
    if state.status != FinalStatus.NEEDS_INPUT or pending is None:
        raise ValueError(f"task {state.task_id} is not waiting for input")
    if not text.strip():
        raise ValueError("the answer is empty")
    if pending.kind != "field" and match_option(pending.options, text) is None:
        raise ValueError(f"{text!r} does not match an option")


def _summary(state: TaskState, runner: Runner) -> dict:
    return {
        "task_id": state.task_id,
        "request": state.request,
        "created_at": state.created_at,
        "status": state.status.value if state.status else None,
        "reason": (state.reason.splitlines() or [""])[0],
        "phase": state.phase,
        "waiting": state.pending.kind if state.pending else None,
        "running": state.task_id in runner.running,
    }


def _detail(state: TaskState, runner: Runner) -> dict:
    report = runner.store.runs_dir / state.task_id / "report.md"
    lines = []
    for rec in runner.store.read_trace(state.task_id):
        line = event_line(rec)
        if line:
            lines.append(Text.from_markup(line).plain)
    pending = state.pending
    return {
        **_summary(state, runner),
        "reason": state.reason,
        "rules_only": state.task_id in runner.rules_only,
        "error": runner.errors.get(state.task_id),
        "pending": None if pending is None else {
            "kind": pending.kind, "question": pending.question, "field": pending.field,
            "options": [o.label for o in pending.options]},
        "steps": [] if state.plan is None else [
            {"id": s.id, "tool": s.tool, "purpose": s.purpose, "status": s.status, "attempts": s.attempts}
            for s in state.plan.steps],
        "lines": lines,
        "report_html": markdown_html(report.read_text(encoding="utf-8")) if report.exists() else None,
    }


# --- report.md to HTML: only what the report uses (headings, tables, lists, bold, code) ------------

_BOLD = re.compile(r"\*\*(.+?)\*\*")
_CODE = re.compile(r"`([^`]+)`")


def _inline(text: str) -> str:
    out = html.escape(text, quote=False)
    out = _CODE.sub(r"<code>\1</code>", out)
    return _BOLD.sub(r"<strong>\1</strong>", out)


def _cells(row: str) -> list[str]:
    return [c.strip() for c in row.strip().strip("|").split("|")]


def markdown_html(md: str) -> str:
    """Escapes all text: report content comes from requests and documents."""
    out: list[str] = []
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            rows = [r for r in block if not re.fullmatch(r"\|[\s|:-]+\|?", r.strip())]
            head, body = rows[0], rows[1:]
            out.append("<table><thead><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in _cells(head))
                       + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in _cells(r)) + "</tr>"
                                 for r in body)
                       + "</tbody></table>")
            continue
        if line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(f"<li>{_inline(lines[i][2:])}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue
        if line.startswith("## "):
            out.append(f"<h4>{_inline(line[3:])}</h4>")
        elif line.startswith("# "):
            out.append(f"<h3>{_inline(line[2:])}</h3>")
        elif line.strip():
            out.append(f"<p>{_inline(line)}</p>")
        i += 1
    return "\n".join(out)
