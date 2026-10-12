"""Human-readable task report (runs/<task_id>/report.md) and short one-line summaries of tool output."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from worker.config import Config
from worker.schemas import FinalStatus, Step, TaskState

_STEP_MARK = {"done": "✓", "failed": "✗", "running": "…", "pending": "·"}
_VERDICT = {True: "supported", False: "doubted", None: "no verdict"}


def summarize(data: dict[str, Any], limit: int = 120) -> str:
    """One line describing a tool's output, e.g. 'path=acme.pdf, invoice_number=INV-1057'."""
    if "outcome" in data:
        out = f"#{data.get('id')}: {data['outcome']}"
    elif "fields" in data:
        f = data["fields"]
        out = (f"{f.get('vendor')} {f.get('invoice_number')}, {f.get('amount')} {f.get('currency')}, "
               f"due {f.get('due_date') or '—'} [{data.get('extractor')}]")
    elif "text" in data:
        out = f"{data.get('path')} ({data.get('chars', len(data['text']))} chars)"
    elif "record" in data:
        r = data["record"]
        out = f"#{r.get('id')} {r.get('vendor')} {r.get('invoice_number')} ({r.get('status')})"
    else:
        out = ", ".join(f"{k}={v}" for k, v in data.items() if not isinstance(v, dict | list))
        if "count" in data:
            out = f"{data['count']} record(s)"
    return out if len(out) <= limit else out[: limit - 1] + "…"


def step_outcome(step: Step) -> str:
    r = step.result
    if r is None:
        return ""
    if r.status == "ok":
        return summarize(r.data)
    if r.status == "error" and r.error:
        return f"{r.error.type}: {r.error.message}"
    return f"asked: {(r.question or '').splitlines()[0]}"


def _cell(value: Any) -> str:
    text = "—" if value in (None, "") else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in rows]
    return lines


def render(state: TaskState, cfg: Config, trace_path: Path) -> str:
    status = state.status.value if state.status else "IN PROGRESS"
    out = [f"# Task {state.task_id}: {status}", "", f"**Reason:** {state.reason or '—'}", "",
           f"**Request:** {state.request}", "", f"Started {state.created_at}", ""]

    if state.spec:
        s = state.spec
        out += ["## Understanding", ""]
        out += _table(["intent", "vendor", "invoice number", "missing", "read by"],
                      [[s.intent, s.vendor, s.invoice_number, ", ".join(s.missing), s.source]])
        out.append("")

    if state.status == FinalStatus.NEEDS_INPUT and state.pending:
        p = state.pending
        out += ["## Waiting for input", "", p.question, ""]
        out += [f"{i}. {o.label}" for i, o in enumerate(p.options, 1)]
        out += ["", f"Answer with `worker answer {state.task_id} \"<number or text>\"`.", ""]

    if state.plan:
        out += [f"## Plan ({state.plan.source})", ""]
        out += _table(["step", "tool", "purpose", "status", "attempts", "outcome"],
                      [[s.id, s.tool, s.purpose, f"{_STEP_MARK[s.status]} {s.status}", s.attempts, step_outcome(s)]
                       for s in state.plan.steps])
        out.append("")

    if critic := state.facts.get("critic"):
        out += [f"## Critic check ({critic['provider']})", ""]
        out += _table(["claim", "verdict", "reason"],
                      [[c["claim"], _VERDICT[c["supported"]], c["reason"]] for c in critic["verdicts"]])
        out.append("")

    if state.verification:
        v = state.verification
        out += [f"## Verification: {v.verdict}", ""]
        out += _table(["check", "result", "expected", "actual"],
                      [[c.name, "✓" if c.passed else "✗", c.expected, c.note or c.actual] for c in v.checks])
        out.append("")

    if state.writes:
        out += ["## Changes made", ""]
        out += [f"- step {w['step']} ({w['tool']}): record #{w.get('record_id')}: {w['outcome']}" for w in state.writes]
        out.append("")

    decisions = [f"- asked: {a['question'].splitlines()[0]} → answered: {a['answer']}" for a in state.answers]
    decisions += [f"- approval for step {sid}: {verdict}" for sid, verdict in state.approvals.items()]
    decisions += [f"- accepted issue: {i}" for i in state.facts.get("accepted_issues", [])]
    decisions += [f"- note: {n}" for n in state.notes + state.facts.get("extraction_notes", [])]
    if decisions:
        out += ["## Decisions and notes", "", *decisions, ""]

    u, b = state.usage, cfg.budgets
    out += ["## Usage", "",
            f"tool executions {u.get('steps', 0)}/{b.max_steps} · replans {u.get('replans', 0)}/{b.max_replans} · "
            f"LLM calls {u.get('llm_calls', 0)}/{b.max_llm_calls} · critic calls {u.get('critic_calls', 0)}", "",
            f"Full trace: `{trace_path}`", ""]
    return "\n".join(out)


def write_report(state: TaskState, cfg: Config, run_dir: Path) -> Path:
    path = run_dir / "report.md"
    path.write_text(render(state, cfg, run_dir / "trace.jsonl"), encoding="utf-8")
    return path
