"""The execution loop end to end: planning, references, retries, questions, resume, stop rules."""

import pytest

from worker.agent.executor import Worker, match_option
from worker.agent.intents import INTENTS
from worker.agent.planner import RefError, resolve_refs, template_plan, validate_plan
from worker.agent.understand import rules_understand
from worker.schemas import FinalStatus, Option, Plan, Step, TaskSpec, ToolResult
from worker.tools.base import Registry, default_registry
from worker.tools.company_app import AppCreate
from worker.tools.extract import ExtractFields
from worker.tools.files import FindDocuments, ReadDocument

HAPPY = "Find the latest invoice from Acme Corp, extract amount and due date, enter it, confirm"
REG = default_registry()
PROCESS = INTENTS["process_invoice"]


def worker(cfg, **kw):
    return Worker(cfg, **kw)


def events(w, state, name):
    return [e for e in w.store.read_trace(state.task_id) if e["event"] == name]


# --- understanding --------------------------------------------------------------------------

@pytest.mark.parametrize("request_, vendor, number", [
    (HAPPY, "Acme Corp", None),
    ("Process the latest Globex Ltd invoice", "Globex Ltd", None),
    ("Enter invoice SL-120 for Stark Logistics.", "Stark Logistics", "SL-120"),
    ("Process the latest invoice", None, None),
])
def test_rules_understand_vendor_and_number(request_, vendor, number):
    spec = rules_understand(request_)
    assert (spec.intent, spec.vendor, spec.invoice_number) == ("process_invoice", vendor, number)
    assert spec.missing == ([] if vendor else ["vendor"])


def test_rules_understand_unsupported():
    assert rules_understand("Book me a flight to Delhi").intent == "unsupported"


# --- planning -------------------------------------------------------------------------------

def _spec(**kw):
    return TaskSpec(raw_request="r", intent="process_invoice", **{"vendor": "Acme Corp", **kw})


def test_template_plan_is_valid(cfg):
    plan = template_plan(_spec(), PROCESS, REG, cfg)
    assert [s.tool for s in plan.steps] == ["find_documents", "read_document", "extract_fields", "app_create"]


@pytest.mark.parametrize("steps, expected", [
    ([], "no steps"),
    ([Step(id="s1", tool="send_email", args={})], "unknown tool"),
    ([Step(id="s1", tool="find_documents", args={"query": "x", "colour": "red"})], "no argument 'colour'"),
    ([Step(id="s1", tool="find_documents", args={"query": "x", "accept_unreadable": True})], "only be set by the user"),
    ([Step(id="s1", tool="read_document", args={})], "missing required argument 'path'"),
    ([Step(id="s1", tool="read_document", args={"path": {"$ref": "s2.path"}}),
      Step(id="s2", tool="find_documents", args={"query": "x"})], "earlier step"),
    ([Step(id="s1", tool="find_documents", args={"query": "x"}),
      Step(id="s2", tool="read_document", args={"path": {"$ref": "s1.body"}})], "no output 'body'"),
    ([Step(id="s1", tool="find_documents", args={"query": ""})], "invalid"),
    ([Step(id="s1", tool="app_search", args={"pick": "first"})], "invalid"),
    ([Step(id="s1", tool="find_documents", args={"query": "x"}),
      Step(id="s1", tool="find_documents", args={"query": "y"})], "duplicate step id"),
    ([Step(id="s1", tool="find_documents", args={"query": "x"})], "never calls app_create"),
])
def test_validate_plan_rejects(steps, expected):
    errors = validate_plan(Plan(steps=steps), REG, PROCESS, max_steps=12)
    assert any(expected in e for e in errors), errors


def test_validate_plan_step_limit():
    steps = [Step(id=f"s{i}", tool="find_documents", args={"query": "x"}) for i in range(5)]
    assert any("limit is 3" in e for e in validate_plan(Plan(steps=steps), REG, PROCESS, max_steps=3))


def test_validate_plan_allows_refs_to_prior_steps():
    prior = [Step(id="s1", tool="extract_fields", status="done")]
    plan = Plan(steps=[Step(id="r1", tool="app_create", args={"invoice": {"$ref": "s1.fields"}})])
    assert validate_plan(plan, REG, PROCESS, max_steps=12, prior=prior) == []


def test_resolve_refs_nested_and_errors():
    done = Step(id="s1", tool="t", status="done", result=ToolResult.ok({"record": {"id": 7}, "path": "a.pdf"}))
    steps = {"s1": done, "s2": Step(id="s2", tool="t")}
    assert resolve_refs({"x": [{"$ref": "s1.record.id"}], "y": 1}, steps) == {"x": [7], "y": 1}
    with pytest.raises(RefError, match="available: record, path"):
        resolve_refs({"$ref": "s1.nope"}, steps)
    with pytest.raises(RefError, match="is pending"):
        resolve_refs({"$ref": "s2.path"}, steps)


# --- answers --------------------------------------------------------------------------------

def test_match_option():
    opts = [Option(label="Acme Corp"), Option(label="Acme Industries"), Option(label="Abort")]
    assert match_option(opts, "2").label == "Acme Industries"
    assert match_option(opts, "acme corp").label == "Acme Corp"
    assert match_option(opts, "industries").label == "Acme Industries"
    assert match_option(opts, "cancel").label == "Abort"
    assert match_option(opts, "yes") is None  # two real options: "yes" is ambiguous
    assert match_option(opts, "acme") is None
    assert match_option(opts, "9") is None
    single = [Option(label="Proceed anyway"), Option(label="Abort")]
    assert match_option(single, "y").label == "Proceed anyway"
    assert match_option(single, "no").label == "Abort"


# --- the loop -------------------------------------------------------------------------------

def test_happy_path_creates_verifies_and_reports(cfg, app_server):
    w = worker(cfg)
    state = w.start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert [s.status for s in state.plan.steps] == ["done"] * 4
    assert state.verification.verdict == "verified"
    [rec] = app_server.invoices()
    assert (rec["invoice_number"], rec["amount"], rec["due_date"]) == ("INV-1057", "4250.00", "2026-10-28")
    assert state.writes[0]["changed"] is True
    report = (cfg.paths.runs_dir / state.task_id / "report.md").read_text()
    assert "SUCCESS" in report and "stored amount" in report
    assert [e["step"] for e in events(w, state, "step_started")] == ["s1", "s2", "s3", "s4"]
    assert w.store.load(state.task_id) == state


def test_missing_vendor_is_asked_then_completed(cfg, app_server):
    w = worker(cfg)
    state = w.start("Process the latest invoice")
    assert state.status == FinalStatus.NEEDS_INPUT and state.pending.kind == "field"
    assert state.plan is None and app_server.invoices() == []
    state = w.answer(state.task_id, "Globex Ltd")
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert app_server.invoices()[0]["invoice_number"] == "GX-2210"


def test_choice_answer_merges_option_args(cfg, app_server):
    w = worker(cfg)
    state = w.start("Process the latest invoice from Acme")
    assert state.status == FinalStatus.NEEDS_INPUT
    assert [o.label for o in state.pending.options] == ["Acme Corp", "Acme Industries", "Abort"]
    with pytest.raises(ValueError, match="does not match"):
        w.answer(state.task_id, "Acme")
    state = w.answer(state.task_id, "2")
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert state.plan.steps[0].args == {"query": "Acme Industries", "exact": True}
    assert state.answers[0]["answer"] == "Acme Industries"


def test_abort_fails_without_writing(cfg, app_server):
    w = worker(cfg)
    state = w.start("Process the latest invoice from Umbrella Supplies")
    assert state.status == FinalStatus.NEEDS_INPUT and "subtotal" in state.pending.question
    state = w.answer(state.task_id, "abort")
    assert state.status == FinalStatus.FAILED and state.reason == "aborted by the user"
    assert app_server.invoices() == []
    with pytest.raises(ValueError, match="not waiting"):
        w.answer(state.task_id, "1")


def test_transient_error_is_retried(cfg, app_server):
    app_server.fault("create", "error", count=1)
    w = worker(cfg)
    state = w.start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert state.plan.steps[3].attempts == 2
    assert [e["after"] for e in events(w, state, "retry")] == ["http_5xx"]
    assert len(app_server.invoices()) == 1


def test_retries_are_bounded(cfg, app_server):
    cfg.app.base_url = "http://127.0.0.1:9"  # nothing listens here
    w = worker(cfg)
    state = w.start(HAPPY)
    assert state.status == FinalStatus.FAILED and "connection" in state.reason
    assert state.plan.steps[3].attempts == cfg.budgets.max_retries


def test_unsupported_request_is_refused(cfg):
    state = worker(cfg).start("Book me a flight to Delhi")
    assert state.status == FinalStatus.FAILED and "not a task I can do" in state.reason
    assert state.plan is None


def _crashing(tool_cls):
    class Crashing(tool_cls):
        def run(self, args, ctx):
            super().run(args, ctx)
            raise KeyboardInterrupt  # the process dies right after the side effect happened

    return Crashing()


def test_crash_after_write_resumes_without_duplicate(cfg, app_server):
    reg = Registry([FindDocuments(), ReadDocument(), ExtractFields(), _crashing(AppCreate)])
    with pytest.raises(KeyboardInterrupt):
        worker(cfg, registry=reg).start(HAPPY)
    w = worker(cfg)
    [state] = w.store.recent()
    assert state.status is None and state.plan.steps[3].status == "running"
    assert len(app_server.invoices()) == 1

    state = w.resume(state.task_id)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert len(app_server.invoices()) == 1
    assert events(w, state, "resume_step")[0]["step"] == "s4"
    assert any("interrupted" in n for n in state.notes)


def test_tool_bug_ends_the_task_cleanly(cfg, app_server):
    class Broken(ReadDocument):
        def run(self, args, ctx):
            raise RuntimeError("boom")

    w = worker(cfg, registry=Registry([FindDocuments(), Broken(), ExtractFields(), AppCreate()]))
    state = w.start(HAPPY)
    assert state.status == FinalStatus.FAILED and "boom" in state.reason
    assert state.plan.steps[1].attempts == 1  # internal errors are not retried
    assert events(w, state, "tool_exception")[0]["traceback"]


def test_step_budget_stops_the_task(cfg, app_server):
    cfg.budgets.max_steps = 4
    w = worker(cfg)
    state = w.start("Process the latest invoice from Umbrella Supplies")
    state = w.answer(state.task_id, "1")  # accept the issue: s3 runs a second time
    assert state.status == FinalStatus.FAILED and "step budget" in state.reason
    assert app_server.invoices() == []


def test_time_budget_stops_the_task(cfg):
    cfg.budgets.task_timeout_s = 0.0
    state = worker(cfg).start(HAPPY)
    assert state.status == FinalStatus.FAILED and "time limit" in state.reason


def test_unverifiable_write_is_partial(cfg, app_server):
    class CreateThenOutage(AppCreate):
        def run(self, args, ctx):
            result = super().run(args, ctx)
            app_server.fault("list", "error", count=-1)  # the app degrades right after the write
            return result

    w = worker(cfg, registry=Registry([FindDocuments(), ReadDocument(), ExtractFields(), CreateThenOutage()]))
    state = w.start(HAPPY)
    assert state.status == FinalStatus.PARTIAL and state.verification.verdict == "inconclusive"
