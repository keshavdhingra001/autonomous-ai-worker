"""The execution loop: understand → plan → execute → verify, with state saved after every transition.

Code decides everything that matters here: which step runs next, whether an error is retried,
when to stop and ask, and what the final status is. The loop is resumable at any point because
the full TaskState is on disk; a step left "running" by a crash is re-run only if its tool is
idempotent.

Right before any write: the company-app records it depends on are read again, its resolved values
must pass the intent's write rule (or nothing is written, whatever the plan said), and an approval
counts only for the exact write it was given for. Right before the request leaves, what is being
sent is saved (`sent_writes`); if its outcome is lost (a crash, a failed read-back), the app is read
before anything is sent or asked again, and a write that landed is completed as this task's own.
"""

from __future__ import annotations

import random
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass

import httpx
from pydantic import ValidationError

from worker.agent.intents import INTENTS, check_write
from worker.agent.planner import PlanError, RefError, iter_refs, make_plan, replan, resolve_refs
from worker.agent.report import summarize, write_report
from worker.agent.state import MAX_ITEMS, RunStore, Trace, now_iso
from worker.agent.understand import QUESTIONS, missing_params, understand
from worker.config import Config
from worker.llm.client import LLMUnavailable
from worker.safety.policy import approval_reason, fingerprint
from worker.schemas import Check, FinalStatus, Option, PendingInput, Step, TaskState, ToolResult
from worker.tools.base import Registry, Tool, ToolContext, default_registry

ABORT, APPROVE, DENY = "Abort", "Approve", "Deny"
_UNCHANGED = ("already present", "no change")
REPLANNABLE = {"invalid_input", "ref_error"}  # mistakes in a plan's arguments, which a new plan can fix
_ABORT_WORDS = {"abort", "cancel", "stop", "quit", "exit"}
_YES_WORDS = {"y", "yes", "approve", "approved", "ok", "okay", "proceed", "continue", "accept"}
_NO_WORDS = {"n", "no", "deny", "denied", "reject"}


class BudgetExceeded(Exception):
    pass


def _not_sending(before: dict | None) -> None:
    pass


@dataclass
class _Run:
    state: TaskState
    trace: Trace
    ctx: ToolContext  # ctx.llm is the task's model session, or None
    deadline: float


def match_option(options: list[Option], text: str) -> Option | None:
    """Match an answer to an option by number, label, keyword (yes/no/abort) or unique label fragment."""
    t = " ".join(text.lower().split()).strip(" .!")
    if not t:
        return None
    if t.isdigit():
        i = int(t) - 1
        return options[i] if 0 <= i < len(options) else None
    by_label = {o.label.lower(): o for o in options}
    if t in by_label:
        return by_label[t]
    if t in _ABORT_WORDS:
        return by_label.get(ABORT.lower()) or by_label.get(DENY.lower())
    if t in _YES_WORDS:
        real = [o for o in options if o.label != ABORT]
        return by_label.get(APPROVE.lower()) or (real[0] if len(real) == 1 else None)
    if t in _NO_WORDS:
        return by_label.get(DENY.lower()) or by_label.get(ABORT.lower())
    hits = [o for o in options if t in o.label.lower()]
    return hits[0] if len(hits) == 1 else None


def _traceback() -> list[str]:
    return traceback.format_exc().splitlines()[-MAX_ITEMS:]


def _check_text(c: Check) -> str:
    if c.note:
        return f"{c.name} ({c.note})"
    return f"{c.name}: expected {c.expected!r}, found {c.actual!r}"


class Worker:
    def __init__(self, cfg: Config, *, llm=None, registry: Registry | None = None,
                 store: RunStore | None = None, on_event: Callable[[dict], None] | None = None):
        self.cfg = cfg
        self.llm = llm
        self.registry = registry or default_registry()
        self.store = store or RunStore(cfg.paths.runs_dir)
        self.on_event = on_event

    # --- public API -----------------------------------------------------------------------

    def start(self, request: str) -> TaskState:
        return self.advance(self.create(request))

    def create(self, request: str) -> TaskState:
        """Record a new task without running it (`advance` runs it), so a caller can show its id first."""
        request = " ".join(request.split())
        if not request:
            raise ValueError("the request is empty")
        state = TaskState(task_id=self.store.new_task_id(), request=request, created_at=now_iso())
        self._trace(state).emit("task_started", task_id=state.task_id, request=request)
        self.store.save(state)
        return state

    def advance(self, state: TaskState) -> TaskState:
        """Run the task until it finishes or needs input."""
        return self._advance(state)

    def resume(self, task_id: str) -> TaskState:
        """Continue an interrupted task. Finished or waiting tasks are returned unchanged."""
        state = self.store.load(task_id)
        if state.status is None:
            self._trace(state).emit("task_resumed", phase=state.phase)
            return self._advance(state)
        return state

    def answer(self, task_id: str, text: str) -> TaskState:
        state = self.store.load(task_id)
        pending = state.pending
        if state.status != FinalStatus.NEEDS_INPUT or pending is None:
            raise ValueError(f"task {state.task_id} is not waiting for input "
                             f"(status: {state.status.value if state.status else 'in progress'})")
        trace = self._trace(state)
        option = None
        if pending.kind == "field":
            label = " ".join(text.split())
            if not label:
                raise ValueError("the answer is empty")
            setattr(state.spec, pending.field, label)
        else:
            option = match_option(pending.options, text)
            if option is None:
                choices = "; ".join(f"{i}) {o.label}" for i, o in enumerate(pending.options, 1))
                raise ValueError(f"{text!r} does not match an option. Choose one of: {choices}")
            label = option.label

        state.answers.append({"kind": pending.kind, "question": pending.question, "answer": label,
                              "step": pending.step_id, "at": now_iso()})
        trace.emit("answer", kind=pending.kind, step=pending.step_id, answer=label)
        state.pending, state.status, state.reason = None, None, ""

        if pending.kind == "approval":
            approved = option.label == APPROVE
            state.approvals[pending.step_id] = "approved" if approved else "denied"
            trace.emit("approval", step=pending.step_id, decision=state.approvals[pending.step_id],
                       fingerprint=pending.fingerprint)
            if not approved:
                self._stop(state, trace, "approval denied; no changes made by that step")
                return self._close(state)
            # it covers the exact write it was given for: anything different is asked again
            state.approved_writes[pending.step_id] = pending.fingerprint or ""
        elif option is not None:
            if option.label == ABORT:
                self._stop(state, trace, "aborted by the user")
                return self._close(state)
            if pending.step_id is None:  # which task the request means
                state.spec.intent, state.spec.candidates = option.args["intent"], []
            else:
                step = self._step(state, pending.step_id)
                step.args = {**step.args, **option.args}
                step.status = "pending"
        return self._advance(state)

    # --- loop -----------------------------------------------------------------------------

    def _trace(self, state: TaskState) -> Trace:
        return self.store.trace(state.task_id, self.on_event)

    def _advance(self, state: TaskState) -> TaskState:
        trace = self._trace(state)
        handlers = {"understand": self._understand, "plan": self._plan,
                    "execute": self._execute, "verify": self._verify}
        try:
            session = self.llm.session(state, self.store.dir(state.task_id) / "llm", trace) if self.llm else None
            with httpx.Client(base_url=self.cfg.app.base_url, timeout=self.cfg.budgets.tool_timeout_s) as http:
                ctx = ToolContext(cfg=self.cfg, http=http, llm=session, state=state, emit=trace.emit)
                run = _Run(state, trace, ctx, time.monotonic() + self.cfg.budgets.task_timeout_s)
                while state.status is None:
                    self._check_deadline(run)
                    handlers[state.phase](run)
                    self.store.save(state)
        except BudgetExceeded as exc:
            self._stop(state, trace, str(exc))
        except Exception as exc:  # a bug must end the task cleanly, with evidence; Ctrl-C/crashes propagate
            trace.emit("internal_error", error=f"{type(exc).__name__}: {exc}", traceback=_traceback())
            self._stop(state, trace, f"internal error: {type(exc).__name__}: {exc}")
        finally:
            self._close(state)
        return state

    def _close(self, state: TaskState) -> TaskState:
        self.store.save(state)
        if state.status is not None:
            write_report(state, self.cfg, self.store.dir(state.task_id))
        return state

    @staticmethod
    def _deadline(run: _Run) -> float:
        """Waiting on model replies does not count: those calls have their own count limit and timeouts,
        so a slow local model makes a task slower instead of failing it."""
        return run.deadline + getattr(run.ctx.llm, "waited_s", 0.0)

    def _check_deadline(self, run: _Run) -> None:
        if time.monotonic() > self._deadline(run):
            raise BudgetExceeded(f"time limit of {self.cfg.budgets.task_timeout_s:g}s for one run reached")

    def _finish(self, state: TaskState, trace: Trace, status: FinalStatus, reason: str) -> None:
        state.status, state.reason, state.phase = status, reason, "done"
        trace.emit("finished", status=status.value, reason=reason)

    def _stop(self, state: TaskState, trace: Trace, reason: str) -> None:
        """End early. PARTIAL if something was already changed in the company app, else FAILED."""
        changed = [w for w in state.writes if w.get("changed")]
        if changed:
            done = "; ".join(f"record #{w.get('record_id')} {w['outcome']}" for w in changed)
            self._finish(state, trace, FinalStatus.PARTIAL, f"{reason}. Changes already made: {done}")
        else:
            self._finish(state, trace, FinalStatus.FAILED, reason)

    def _ask(self, state: TaskState, trace: Trace, pending: PendingInput) -> None:
        state.pending, state.status, state.reason = pending, FinalStatus.NEEDS_INPUT, pending.question
        trace.emit("question", kind=pending.kind, step=pending.step_id, question=pending.question,
                   options=[o.label for o in pending.options])

    @staticmethod
    def _step(state: TaskState, step_id: str | None) -> Step:
        return next(s for s in state.plan.steps if s.id == step_id)

    # --- phases ---------------------------------------------------------------------------

    def _understand(self, run: _Run) -> None:
        state = run.state
        if state.spec is None:
            state.spec = understand(state.request, run.ctx.llm, state.notes)
            run.trace.emit("understood", **state.spec.model_dump(exclude={"raw_request"}))
        spec = state.spec
        if spec.intent not in INTENTS:
            if spec.candidates:
                return self._ask(state, run.trace, PendingInput(
                    kind="choice", question="Which task do you mean? The request does not plainly state one task "
                                            "I can do.",
                    options=[*(Option(label=INTENTS[c].description[:1].upper() + INTENTS[c].description[1:],
                                      args={"intent": c}) for c in spec.candidates), Option(label=ABORT)]))
            supported = "; ".join(d.description for d in INTENTS.values())
            why = f": {spec.refusal}. Nothing was changed" if spec.refusal else ""
            return self._finish(state, run.trace, FinalStatus.FAILED,
                                f"this request is not a task I can do{why}. Supported: {supported}")
        spec.missing = missing_params(spec)
        if spec.missing:
            name = spec.missing[0]
            return self._ask(state, run.trace, PendingInput(
                kind="field", field=name, question=QUESTIONS.get(name, f"What is the {name.replace('_', ' ')}?")))
        state.phase = "plan"

    def _plan(self, run: _Run) -> None:
        state = run.state
        try:
            state.plan = make_plan(state.spec, INTENTS[state.spec.intent], self.registry, self.cfg,
                                   run.ctx.llm, state.notes)
        except PlanError as exc:
            return self._stop(state, run.trace, f"no valid plan: {exc}")
        run.trace.emit("planned", source=state.plan.source, provider=state.plan.provider,
                       steps=[s.model_dump(include={"id", "tool", "args", "purpose"}) for s in state.plan.steps])
        state.phase = "execute"

    def _execute(self, run: _Run) -> None:
        state, trace = run.state, run.trace
        while True:
            step = next((s for s in state.plan.steps if s.status in ("pending", "running")), None)
            if step is None:
                state.phase = "verify"
                return
            self._check_deadline(run)
            tool = self.registry.get(step.tool)

            if step.status == "running":  # interrupted by a crash in an earlier run
                trace.emit("resume_step", step=step.id, tool=step.tool, idempotent=tool.idempotent)
                if not tool.idempotent:
                    step.status = "failed"
                    step.result = ToolResult.fail("interrupted", "interrupted mid-run; not safe to repeat")
                    return self._stop(state, trace, f"step {step.id} ({step.tool}) was interrupted and is not "
                                                    "safe to repeat; check the company app manually")
                if step.id in state.sent_writes:  # its request may have reached the app: look before anything else
                    landed = self._lost_write(run, step, tool)
                    if landed is not None and landed.status == "ok":
                        state.notes.append(f"step {step.id} ({step.tool}) was interrupted after sending its write; "
                                           "the company app shows it landed, so it was not sent or asked again")
                        self._done(state, step, tool, landed)
                        continue
                    if landed is not None:
                        step.status, step.result = "failed", landed
                        return self._stop(state, trace, f"step {step.id} ({step.tool}) was interrupted after sending "
                                                        "its write, and the company app cannot be read to tell whether "
                                                        f"it landed ({landed.error.type}: {landed.error.message}); "
                                                        "nothing was sent again; check the company app")
                state.notes.append(f"step {step.id} ({step.tool}) was interrupted and re-run on resume "
                                   "(safe: the tool is idempotent)")

            try:
                args = tool.Args.model_validate(resolve_refs(step.args, {s.id: s for s in state.plan.steps}))
            except (RefError, ValidationError) as exc:
                bad = (ToolResult.fail("ref_error", str(exc)) if isinstance(exc, RefError) else
                       ToolResult.fail("invalid_input", "; ".join(
                           f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:3])))
                step.status, step.result = "failed", bad
                trace.emit("step_result", step=step.id, tool=step.tool, status="error", error=bad.error)
                if self._replan(run, step):
                    continue
                return self._stop(state, trace, f"step {step.id} ({step.tool}) has unusable arguments: "
                                                f"{bad.error.message}")

            if tool.side_effect == "write":
                if self._refresh_reads(run, step):
                    continue  # a record it depends on changed: that read runs again first
                values = args.model_dump(mode="json")
                problem, shown = check_write(INTENTS[state.spec.intent], state, tool.name, values, self.cfg)
                if problem:
                    step.status, step.result = "failed", ToolResult.fail("refused", problem)
                    trace.emit("write_refused", step=step.id, tool=step.tool, reason=problem)
                    return self._stop(state, trace, f"step {step.id} ({step.tool}) refused, nothing written by it: "
                                                    f"{problem}")
                exact = fingerprint(tool.name, values, shown)
                reason = approval_reason(tool.name, values, self.cfg, shown)
                if reason and state.approved_writes.get(step.id) != exact:
                    step.status = "pending"
                    return self._ask(state, trace, PendingInput(
                        kind="approval", step_id=step.id, fingerprint=exact,
                        question=f"Step {step.id} ({step.purpose or step.tool}) needs approval: {reason}. Approve?",
                        options=[Option(label=APPROVE), Option(label=DENY)]))
                run.ctx.sending = self._journal(run, step, exact, reason is not None, values)

            if step.status == "pending":
                if state.usage["steps"] >= self.cfg.budgets.max_steps:
                    raise BudgetExceeded(f"step budget used up ({self.cfg.budgets.max_steps} tool executions)")
                state.usage["steps"] += 1
                step.status = "running"
                self.store.save(state)  # a crash from here on leaves the step visibly "running"

            result = self._run_tool(run, step, tool, args)
            run.ctx.sending = _not_sending
            state.sent_writes.pop(step.id, None)  # its outcome is known now
            step.result = result
            if result.status == "ok":
                self._done(state, step, tool, result)
                continue
            if result.status == "needs_input":
                step.status = "pending"
                return self._ask(state, trace, PendingInput(
                    kind="choice", question=result.question or "How should I continue?", step_id=step.id,
                    options=[*result.options, Option(label=ABORT)]))
            step.status = "failed"
            if result.error.type in REPLANNABLE and self._replan(run, step):
                continue
            return self._stop(state, trace, f"step {step.id} ({step.tool}) failed: "
                                            f"{result.error.type}: {result.error.message}")

    def _done(self, state: TaskState, step: Step, tool: Tool, result: ToolResult) -> None:
        step.status, step.result = "done", result
        state.facts.update(result.facts)
        if tool.side_effect == "write":
            outcome = str(result.data.get("outcome", "done"))
            state.writes.append({"step": step.id, "tool": step.tool, "record_id": result.data.get("id"),
                                 "outcome": outcome, "changed": not outcome.startswith(_UNCHANGED)})
        self.store.save(state)

    def _journal(self, run: _Run, step: Step, exact: str, needs_approval: bool,
                 values: dict) -> Callable[[dict | None], None]:
        """The `ctx.sending` callback for one write: saves what is being sent before the request leaves."""
        def sending(before: dict | None) -> None:
            run.state.sent_writes[step.id] = {"fingerprint": exact, "needs_approval": needs_approval,
                                              "args": values, "before": before}
            self.store.save(run.state)

        return sending

    def _lost_write(self, run: _Run, step: Step, tool: Tool) -> ToolResult | None:
        """Whether the write `step` sent before an interruption landed, read from the company app (with
        retries), never from what this task recorded. Only the write that was approved and still passes the
        task's write rule can be credited. An ok result: it landed. An error: the app cannot tell. None: it
        did not land, or cannot be credited; the step then runs again the normal way."""
        state = run.state
        sent = state.sent_writes.pop(step.id)
        approved = not sent["needs_approval"] or state.approved_writes.get(step.id) == sent["fingerprint"]
        problem, _ = check_write(INTENTS[state.spec.intent], state, tool.name, sent["args"], self.cfg)
        if problem or not approved:
            run.trace.emit("write_reconciled", step=step.id, verdict="not credited",
                           reason=problem or "not the write that was approved")
            return None
        b = self.cfg.budgets
        backoff = b.retry_backoff_s or [0.0]
        args = tool.Args.model_validate(sent["args"])
        for attempt in range(1, b.max_retries + 1):
            result = tool.reconcile(args, sent["before"], run.ctx)
            if result is None or result.status == "ok" or not result.error.retryable or attempt == b.max_retries:
                break
            time.sleep(backoff[min(attempt - 1, len(backoff) - 1)])
        verdict = "not landed as sent" if result is None else "landed" if result.status == "ok" else "unknown"
        run.trace.emit("write_reconciled", step=step.id, verdict=verdict)
        if verdict == "unknown":
            state.sent_writes[step.id] = sent  # still unknown: keep the record of what was sent
        return result

    def _refresh_reads(self, run: _Run, write: Step) -> bool:
        """Read the company app again right before a write: the task may have waited a long time for an
        answer, and the record or the latest invoice may have changed since.

        Every finished step the write depends on whose tool is a cheap read of live data runs once more.
        If one now returns something else, it and the reads built on it are reset to run again, so the
        write, its checks and its approval follow the current records. Returns whether anything was reset.
        """
        steps = run.state.plan.steps
        by_id = {s.id: s for s in steps}
        deps: dict[str, Step] = {}
        todo = [write]
        while todo:
            for target in iter_refs(todo.pop().args):
                src = by_id.get(target.partition(".")[0])
                if src is not None and src.status == "done" and src.id not in deps:
                    deps[src.id] = src
                    todo.append(src)
        stale = set()
        for src in deps.values():
            tool = self.registry.get(src.tool)
            if not tool.refresh_before_write:
                continue
            try:
                fresh = tool.run(tool.Args.model_validate(resolve_refs(src.args, by_id)), run.ctx)
            except Exception:  # whatever went wrong, the step runs again the normal way and reports it
                fresh = None
            changed = fresh is None or fresh.status != "ok" or fresh.data != src.result.data
            run.trace.emit("recheck", step=src.id, before=write.id, changed=changed)
            if changed:
                stale.add(src.id)
        if not stale:
            return False
        for s in steps:  # plan order: a step only depends on earlier ones
            if s.id in deps and self.registry.get(s.tool).side_effect == "read" and (
                    s.id in stale or any(t.partition(".")[0] in stale for t in iter_refs(s.args))):
                stale.add(s.id)
                s.status, s.result = "pending", None
        if write.status == "running":
            write.status = "pending"
        run.state.notes.append(f"records read for step {write.id} changed before it ran; read them again: "
                               f"{', '.join(sorted(stale))}")
        return True

    def _replan(self, run: _Run, failed: Step) -> bool:
        """Replace the rest of a model-written plan after `failed`. Template plans are never replanned."""
        state, session = run.state, run.ctx.llm
        if (state.plan.source != "llm" or session is None or not session.available("plan")
                or state.usage["replans"] >= self.cfg.budgets.max_replans):
            return False
        state.usage["replans"] += 1
        error = f"{failed.result.error.type}: {failed.result.error.message}"
        try:
            steps, provider = replan(state, failed, error, INTENTS[state.spec.intent], self.registry, self.cfg,
                                     session)
        except (LLMUnavailable, PlanError) as exc:
            state.notes.append(f"replanning after step {failed.id} failed: {exc}")
            run.trace.emit("replan_failed", step=failed.id, error=str(exc))
            return False
        state.plan.steps = [s for s in state.plan.steps if s.status in ("done", "failed")] + steps
        state.notes.append(f"step {failed.id} failed ({error}); replanned the remaining steps ({provider})")
        run.trace.emit("replanned", after=failed.id, provider=provider,
                       steps=[s.model_dump(include={"id", "tool", "args", "purpose"}) for s in steps])
        self.store.save(state)
        return True

    def _run_tool(self, run: _Run, step: Step, tool: Tool, args) -> ToolResult:
        """Run one step, retrying retryable errors with backoff when repeating the call is safe."""
        b = self.cfg.budgets
        backoff = b.retry_backoff_s or [0.0]
        may_retry = tool.side_effect == "read" or tool.idempotent
        attempt = 0
        while True:
            attempt += 1
            step.attempts += 1
            run.trace.emit("step_started", step=step.id, tool=step.tool, attempt=attempt,
                           args=args.model_dump(mode="json", exclude_unset=True))
            t0 = time.monotonic()
            sent = run.state.sent_writes.get(step.id) if attempt > 1 else None
            try:
                # the last attempt sent its request and lost the outcome: look in the app before sending again
                result = tool.reconcile(args, sent["before"], run.ctx) if sent else None
                if result is None:
                    result = tool.run(args, run.ctx)
            except Exception as exc:  # a tool bug is a non-retryable failure of that step, not of the worker
                run.trace.emit("tool_exception", step=step.id, error=f"{type(exc).__name__}: {exc}",
                               traceback=_traceback())
                result = ToolResult.fail("internal", f"{tool.name} crashed: {type(exc).__name__}: {exc}")
            summary = (summarize(result.data) if result.status == "ok" else
                       result.error.message if result.error else (result.question or "").splitlines()[0])
            run.trace.emit("step_result", step=step.id, tool=step.tool, attempt=attempt, status=result.status,
                           ms=round((time.monotonic() - t0) * 1000), summary=summary, error=result.error,
                           data=result.data)
            err = result.error
            if result.status != "error" or not (err.retryable and may_retry) or attempt >= b.max_retries:
                return result
            delay = backoff[min(attempt - 1, len(backoff) - 1)] * random.uniform(1.0, 1.2)
            if time.monotonic() + delay > self._deadline(run):
                return result
            run.trace.emit("retry", step=step.id, after=err.type, next_attempt=attempt + 1, delay_s=round(delay, 3))
            time.sleep(delay)

    def _verify(self, run: _Run) -> None:
        state, trace = run.state, run.trace
        intent = INTENTS[state.spec.intent]
        v = intent.verify(state, self.cfg)
        state.verification = v
        trace.emit("verified", verdict=v.verdict, passed=sum(c.passed for c in v.checks), total=len(v.checks),
                   failed=[_check_text(c) for c in v.failed_checks])
        wrote = any(w.get("changed") for w in state.writes)
        if v.verdict == "verified":
            return self._finish(state, trace, FinalStatus.SUCCESS, intent.describe(state))
        failed = "; ".join(_check_text(c) for c in v.failed_checks)
        if v.verdict == "inconclusive":
            status = FinalStatus.PARTIAL if wrote else FinalStatus.FAILED
            extra = "; the write was reported done but could not be confirmed" if wrote else ""
            return self._finish(state, trace, status, f"could not verify the outcome: {failed}{extra}")
        reason = f"verification found {v.verdict}: {failed}"
        if wrote:
            reason += "; a record was written; manual review needed"
        self._finish(state, trace, FinalStatus.FAILED, reason)
