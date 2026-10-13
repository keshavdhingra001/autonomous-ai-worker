"""Command-line interface.

  worker run "Find the latest invoice from Acme Corp, extract amount and due date, enter it, confirm"
  worker answer TASK ANSWER      worker resume TASK      worker replay TASK
  worker status [TASK]           worker trace TASK       worker doctor
  worker serve                   (the same, as a web page on http://127.0.0.1:8800/)

TASK accepts a full id, `last`, or a unique prefix. Exit codes: 0 SUCCESS, 1 FAILED, 2 PARTIAL,
3 NEEDS_INPUT.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.table import Table

from worker.agent.executor import Worker
from worker.agent.state import RunStore
from worker.config import Config, load_config
from worker.llm.client import LLMClient, planning, provider_order
from worker.schemas import FinalStatus, TaskState
from worker.tools.files import SUPPORTED

EXIT = {FinalStatus.SUCCESS: 0, FinalStatus.FAILED: 1, FinalStatus.PARTIAL: 2, FinalStatus.NEEDS_INPUT: 3}
STYLE = {FinalStatus.SUCCESS: "green", FinalStatus.FAILED: "red", FinalStatus.PARTIAL: "yellow",
         FinalStatus.NEEDS_INPUT: "cyan"}
console = Console(highlight=False)


def esc(value) -> str:
    return escape(str(value))


# --- live event lines ---------------------------------------------------------------------

def _short_args(args: dict) -> str:
    parts = []
    for k, v in args.items():
        if v in (None, False, "") or k in ("text",):
            continue
        if isinstance(v, dict | list):
            v = "{…}"
        elif isinstance(v, str) and len(v) > 40:
            v = v[:39] + "…"
        parts.append(f"{k}={v}")
    return " ".join(parts)


def event_line(rec: dict) -> str | None:
    """One display line (rich markup) for a trace event, or None for events not shown live."""
    ev = rec.get("event")
    step = esc(rec.get("step", ""))
    if ev == "understood":
        return (f"[dim]•[/] understood: {esc(rec.get('intent'))}, vendor={esc(rec.get('vendor') or '?')}"
                + (f", invoice={esc(rec['invoice_number'])}" if rec.get("invoice_number") else ""))
    if ev == "planned":
        steps = " → ".join(f"{s['id']} {s['tool']}" for s in rec.get("steps", []))
        return f"[dim]•[/] plan ({esc(rec.get('source'))}): {esc(steps)}"
    if ev == "step_started" and rec.get("attempt") == 1:
        return f"[bold]▶[/] {step} {esc(rec.get('tool'))} {esc(_short_args(rec.get('args') or {}))}"
    if ev == "step_result":
        if rec.get("status") == "ok":
            return f"  [green]✓[/] {step} {esc(rec.get('summary', ''))} [dim]({rec.get('ms')} ms)[/]"
        if rec.get("status") == "error":
            err = rec.get("error") or {}
            return f"  [red]✗[/] {step} {esc(err.get('type'))}: {esc(err.get('message'))}"
        return None
    if ev == "retry":
        return (f"  [yellow]↻[/] {step} retry #{rec.get('next_attempt')} in {rec.get('delay_s')}s "
                f"after {esc(rec.get('after'))}")
    if ev == "read_back":
        verdict = "write confirmed" if rec.get("confirmed") else "not written"
        return f"  [cyan]⟲[/] read-back after {esc(rec.get('after'))}: {verdict}"
    if ev == "resume_step":
        return f"[yellow]⟳[/] resuming interrupted step {step} ({esc(rec.get('tool'))})"
    if ev == "answer":
        return f"[dim]•[/] answer: {esc(rec.get('answer'))}"
    if ev == "verified":
        return f"[dim]•[/] verification: {esc(rec.get('verdict'))} ({rec.get('passed')}/{rec.get('total')} checks passed)"
    if ev == "llm_call":
        who = f"{esc(rec.get('role'))} via {esc(rec.get('provider'))}"
        if rec.get("cached"):
            return f"  [magenta]◆[/] {who} [dim](cached)[/]"
        if rec.get("error"):
            return f"  [magenta]◆[/] {who} failed: {esc(rec['error'])}"
        return f"  [magenta]◆[/] {who} [dim]({rec.get('ms')} ms)[/]"
    if ev == "llm_provider_disabled":
        return f"[yellow]![/] {esc(rec.get('provider'))} skipped for this session: {esc(rec.get('reason'))}"
    if ev == "replanned":
        steps = " → ".join(f"{s['id']} {s['tool']}" for s in rec.get("steps", []))
        return f"[yellow]⟲[/] replanned after {esc(rec.get('after'))}: {esc(steps)}"
    if ev in ("internal_error", "tool_exception"):
        return f"[red]![/] {step} {esc(rec.get('error'))}".replace("  ", " ")
    return None


def _sink(rec: dict) -> None:
    line = event_line(rec)
    if line:
        console.print(line)


# --- commands -----------------------------------------------------------------------------

def _worker(cfg: Config, args, offline: bool = False) -> Worker:
    """A Worker with the model chain, unless --no-llm. Offline means cached model replies only."""
    if getattr(args, "critic", False):
        cfg.llm.critic_enabled = True
    offline = offline or getattr(args, "offline", False)
    llm = None
    if not getattr(args, "no_llm", False) and (offline or any(p.enabled for p in cfg.llm.providers)):
        llm = LLMClient(cfg, offline=offline)
    return Worker(cfg, llm=llm, on_event=_sink)


def _show_question(state: TaskState) -> None:
    p = state.pending
    console.print(f"\n[bold cyan]?[/] {esc(p.question)}")
    for i, o in enumerate(p.options, 1):
        console.print(f"  {i}. {esc(o.label)}")


def _drive(worker: Worker, state: TaskState, interactive: bool) -> int:
    """Ask pending questions on the terminal until the task finishes or input runs out."""
    while interactive and state.status == FinalStatus.NEEDS_INPUT:
        _show_question(state)
        try:
            text = console.input("[bold]> [/]")
        except EOFError:
            console.print("[dim](no input: the task stays paused)[/]")
            break
        try:
            state = worker.answer(state.task_id, text)
        except ValueError as exc:
            console.print(f"[red]{esc(exc)}[/]")
    return _outcome(worker, state, show_question=not interactive)


def _outcome(worker: Worker, state: TaskState, show_question: bool = True) -> int:
    if state.status is None:
        console.print(f"\n[yellow]task {state.task_id} is still in progress[/] (resume with "
                      f"`worker resume {state.task_id}`)")
        return 1
    if state.status == FinalStatus.NEEDS_INPUT:
        if show_question:
            _show_question(state)
        console.print(f"\n[cyan]■ NEEDS_INPUT[/]  answer with: worker answer {state.task_id} \"<number or text>\"")
    else:
        console.print(f"\n[{STYLE[state.status]}]■ {state.status.value}[/]  {esc(state.reason)}")
    report = worker.store.runs_dir / state.task_id / "report.md"
    console.print(f"[dim]task {state.task_id} · report {report}[/]")
    return EXIT[state.status]


def cmd_run(args, cfg: Config) -> int:
    worker = _worker(cfg, args)
    state = worker.start(args.request)
    return _drive(worker, state, interactive=not args.non_interactive)


def cmd_answer(args, cfg: Config) -> int:
    worker = _worker(cfg, args)
    state = worker.answer(args.task, args.answer)
    return _drive(worker, state, interactive=not args.non_interactive)


def cmd_resume(args, cfg: Config) -> int:
    worker = _worker(cfg, args)
    state = worker.resume(args.task)
    return _drive(worker, state, interactive=not args.non_interactive)


def cmd_replay(args, cfg: Config) -> int:
    """Run a past task's request again with cached model replies only and the answers given the first time."""
    worker = _worker(cfg, args, offline=True)
    old = worker.store.load(args.task)
    console.print(f"[dim]replaying {old.task_id}: {esc(old.request)}[/]")
    answers = [a["answer"] for a in old.answers]
    state = worker.start(old.request)
    while state.status == FinalStatus.NEEDS_INPUT and answers:
        state = worker.answer(state.task_id, answers.pop(0))
    return _drive(worker, state, interactive=not args.non_interactive)


def cmd_status(args, cfg: Config) -> int:
    store = RunStore(cfg.paths.runs_dir)
    if args.task:
        tid = store.resolve(args.task)
        report = store.runs_dir / tid / "report.md"
        if report.exists():
            console.print(Markdown(report.read_text(encoding="utf-8")))
        else:
            state = store.load(tid)
            console.print(f"task {tid}: in progress (phase {state.phase}); resume with `worker resume {tid}`")
        return 0
    table = Table("task", "status", "request", "reason", box=None, pad_edge=False)
    table.columns[0].no_wrap = True
    for s in store.recent(15):
        status = s.status.value if s.status else "…"
        table.add_row(s.task_id, f"[{STYLE.get(s.status, 'white')}]{status}[/]", esc(s.request[:60]),
                      esc((s.reason.splitlines() or [""])[0][:70]))
    console.print(table)
    return 0


def cmd_trace(args, cfg: Config) -> int:
    store = RunStore(cfg.paths.runs_dir)
    table = Table("time", "event", "step", "details", box=None, pad_edge=False)
    for rec in store.read_trace(args.task):
        details = {k: v for k, v in rec.items() if k not in ("ts", "event", "step", "traceback")}
        text = json.dumps(details, ensure_ascii=False, default=str)
        table.add_row(rec["ts"][11:23], rec["event"], rec.get("step", ""), esc(text[:160] + ("…" if len(text) > 160 else "")))
    console.print(table)
    return 0


def cmd_serve(args, cfg: Config) -> int:
    import uvicorn

    from worker.web import LOCAL_HOSTS, create_app

    llm = _worker(cfg, args).llm
    local = args.host in LOCAL_HOSTS
    if not local:
        console.print(f"[yellow]warning:[/] listening on {esc(args.host)}: anyone who can reach this port can "
                      "start tasks and approve writes to the company app")
    console.print(f"worker page: [bold]http://{esc(args.host)}:{args.port}/[/]  (Ctrl+C to stop)")
    uvicorn.run(create_app(cfg, llm=llm, hosts=LOCAL_HOSTS if local else ["*"]), host=args.host,
                port=args.port, log_level="warning", workers=1)
    return 0


# --- doctor -------------------------------------------------------------------------------

def _mem_available_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return None


def _model_listed(model: str, ids: list[str]) -> bool:
    return any(i == model or i.removeprefix("models/") == model for i in ids)


def _check_provider(p) -> tuple[str, str]:
    if not p.base_url:
        return "off", f"no base URL (set {p.name.upper()}_BASE_URL to enable)"
    if p.api_key_env and p.api_key is None and not p.local:
        return "off", f"no {p.api_key_env} in .env"
    headers = {"Authorization": f"Bearer {p.api_key.get_secret_value()}"} if p.api_key else {}
    try:
        r = httpx.get(f"{p.base_url}/models", headers=headers, timeout=10)
    except httpx.HTTPError as exc:
        if p.local:
            return "fail", f"nothing answering at {p.base_url}: is the server running? ({type(exc).__name__})"
        return "fail", f"unreachable: {type(exc).__name__}"
    if r.status_code in (401, 403):
        if p.api_key is None:
            return "fail", f"the server wants a key (HTTP {r.status_code}); set {p.api_key_env or 'one'} in .env"
        return "fail", f"key rejected (HTTP {r.status_code}); check {p.api_key_env}"
    if r.status_code != 200:
        return "warn", f"GET /models returned HTTP {r.status_code}"
    try:
        ids = [m.get("id", "") for m in r.json().get("data", [])]
    except (ValueError, AttributeError):
        return "warn", "GET /models returned an unexpected body"
    if _model_listed(p.model, ids):
        return "ok", f"{p.model} available ({', '.join(p.roles)})"
    listed = f": {', '.join(ids[:5])}{', …' if len(ids) > 5 else ''}" if p.local and ids else f" ({len(ids)} models)"
    return "warn", f"model {p.model!r} not listed{listed}; check {p.name.upper()}_MODEL"


def _planner_row(cfg: Config, up: list) -> tuple[str, str, str]:
    """Who writes plans, as `planning()` decides it, among the providers that answered."""
    mode = planning(cfg)
    if mode == "template":
        why = ("LLM_PLANNER=template" if cfg.llm.planner == "template" else
               "local models come first, so the slow local planning call is skipped; "
               "LLM_PLANNER=cloud lets the cloud plan, LLM_PLANNER=local the local model")
        return "planner", "ok", f"built-in templates ({why})"
    names = [p.name for p in up if "plan" in p.roles and p.local == (mode == "local")]
    if not names:
        return "planner", "warn", f"{mode} planning, but no {mode} model is up: built-in templates"
    where = "local model, works offline" if mode == "local" else "cloud model"
    return "planner", "ok", f"{where}: {' → '.join(names)}; the template if no valid plan comes back"

def cmd_doctor(args, cfg: Config) -> int:
    rows: list[tuple[str, str, str]] = []
    py = sys.version_info
    rows.append(("python", "ok" if py >= (3, 11) else "fail", f"{py.major}.{py.minor}.{py.micro}"))

    docs = cfg.paths.documents_dir
    count = sum(1 for p in docs.iterdir() if p.suffix.lower() in SUPPORTED) if docs.is_dir() else 0
    rows.append(("documents", "ok" if count else "fail", f"{count} document(s) in {docs}"))

    try:
        cfg.paths.runs_dir.mkdir(parents=True, exist_ok=True)
        probe = cfg.paths.runs_dir / ".write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        rows.append(("runs dir", "ok", f"{cfg.paths.runs_dir} is writable"))
    except OSError as exc:
        rows.append(("runs dir", "fail", str(exc)))

    gb = _mem_available_gb()
    if gb is not None:
        rows.append(("memory", "ok" if gb >= 1 else "warn", f"{gb:.1f} GB available"))

    try:
        ok = httpx.get(f"{cfg.app.base_url}/health", timeout=3).status_code == 200
        rows.append(("company app", "ok" if ok else "fail", cfg.app.base_url))
    except httpx.HTTPError:
        rows.append(("company app", "fail", f"{cfg.app.base_url} unreachable (start it: python -m company_app)"))

    enabled = []
    for p in cfg.llm.providers:
        level, detail = _check_provider(p)
        rows.append((f"llm: {p.name}", level, detail))
        if level == "ok":
            enabled.append(p)
    if not any(set(p.roles) - {"critic"} for p in enabled):
        rows.append(("llm", "warn", "no model available: rule-based understanding, planning and extraction only"))
    else:
        up = [p for p in provider_order(cfg) if p.name in {e.name for e in enabled}]
        order = " → ".join(p.name for p in up)
        groups = {p.local for p in up}
        if len(groups) == 2:
            flip = "local" if cfg.llm.prefer == "cloud" else "cloud"
            rows.append(("llm order", "ok", f"{cfg.llm.prefer} first: {order} (LLM_PREFER={flip} to flip)"))
        else:
            rows.append(("llm order", "ok", f"{'local' if True in groups else 'cloud'} only: {order}"))
        rows.append(_planner_row(cfg, up))
    if cfg.llm.critic_enabled:
        critics = [p.name for p in enabled if "critic" in p.roles]
        rows.append(("critic", "ok" if critics else "warn",
                     f"enabled: {', '.join(critics)}" if critics else "enabled, but no critic provider is up"))
    else:
        rows.append(("critic", "off", "disabled (CRITIC_ENABLED=1 or --critic to enable)"))

    marks = {"ok": "[green]✓[/]", "warn": "[yellow]![/]", "fail": "[red]✗[/]", "off": "[dim]–[/]"}
    table = Table("", "check", "detail", box=None, pad_edge=False)
    for name, level, detail in rows:
        table.add_row(marks[level], esc(name), esc(detail))
    console.print(table)
    return 1 if any(level == "fail" for _, level, _ in rows) else 0


# --- entry point --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="worker", description="Autonomous AI task worker")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, func, help_: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_)
        p.set_defaults(func=func)
        return p

    def interactive(p: argparse.ArgumentParser, models: bool = True) -> None:
        p.add_argument("--non-interactive", action="store_true",
                       help="never prompt; leave questions pending (exit code 3)")
        if models:
            p.add_argument("--no-llm", action="store_true", help="rules and templates only; no model calls")
            p.add_argument("--offline", action="store_true", help="use cached model replies only")
            p.add_argument("--critic", action="store_true", help="enable the critic model for this run")

    p = add("run", cmd_run, "run a task described in plain language")
    p.add_argument("request")
    interactive(p)
    p = add("answer", cmd_answer, "answer a paused task's question and continue")
    p.add_argument("task")
    p.add_argument("answer")
    interactive(p)
    p = add("resume", cmd_resume, "continue an interrupted task")
    p.add_argument("task")
    interactive(p)
    p = add("replay", cmd_replay, "run a past task again (cached model replies, same answers)")
    p.add_argument("task")
    interactive(p, models=False)
    p = add("status", cmd_status, "list recent tasks, or show one task's report")
    p.add_argument("task", nargs="?")
    p = add("trace", cmd_trace, "show a task's event trace")
    p.add_argument("task")
    add("doctor", cmd_doctor, "check the environment, the company app and the model providers")
    p = add("serve", cmd_serve, "the same as a web page: start tasks, answer questions and approvals")
    p.add_argument("--port", type=int, default=8800)
    p.add_argument("--host", default="127.0.0.1", help="keep the default unless you know who can reach it")
    p.add_argument("--no-llm", action="store_true", help="rules and templates only; no model calls")
    p.add_argument("--critic", action="store_true", help="enable the critic model")
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # a Windows console or a redirect may not take ✓ ▶ ■ →
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    try:
        return args.func(args, load_config())
    except (KeyError, ValueError) as exc:
        console.print(f"[red]error:[/] {esc(exc.args[0] if exc.args else exc)}")
        return 1
    except KeyboardInterrupt:
        console.print("\n[yellow]interrupted[/]; continue with `worker resume last`")
        return 130
