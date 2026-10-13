"""Execution-loop mechanics: understanding, plan validation, references, answers, stop rules.

User-visible scenarios (the failure matrix) live in test_scenarios.py."""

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
    prior = [Step(id="s1", tool="find_documents", args={"query": "Acme Corp"}, status="done"),
             Step(id="s2", tool="read_document", args={"path": {"$ref": "s1.path"}}, status="done"),
             Step(id="s3", tool="extract_fields", args={"text": {"$ref": "s2.text"}}, status="done")]
    plan = Plan(steps=[Step(id="r1", tool="app_create", args={"invoice": {"$ref": "s3.fields"}})])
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

def test_choice_answer_merges_option_args(cfg, app_server):
    w = Worker(cfg)
    state = w.start("Process the latest invoice from Acme")
    assert state.status == FinalStatus.NEEDS_INPUT
    assert [o.label for o in state.pending.options] == ["Acme Corp", "Acme Industries", "Abort"]
    with pytest.raises(ValueError, match="does not match"):
        w.answer(state.task_id, "Acme")
    state = w.answer(state.task_id, "2")
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert state.plan.steps[0].args == {"query": "Acme Industries", "exact": True}
    assert state.answers[0]["answer"] == "Acme Industries"


def test_tool_bug_ends_the_task_cleanly(cfg, app_server):
    class Broken(ReadDocument):
        def run(self, args, ctx):
            raise RuntimeError("boom")

    w = Worker(cfg, registry=Registry([FindDocuments(), Broken(), ExtractFields(), AppCreate()]))
    state = w.start(HAPPY)
    assert state.status == FinalStatus.FAILED and "boom" in state.reason
    assert state.plan.steps[1].attempts == 1  # internal errors are not retried
    assert events(w, state, "tool_exception")[0]["traceback"]


def test_time_budget_stops_the_task(cfg):
    cfg.budgets.task_timeout_s = 0.0
    state = Worker(cfg).start(HAPPY)
    assert state.status == FinalStatus.FAILED and "time limit" in state.reason


def test_unverifiable_write_is_partial(cfg, app_server):
    class CreateThenOutage(AppCreate):
        def run(self, args, ctx):
            result = super().run(args, ctx)
            app_server.fault("list", "error", count=-1)  # the app degrades right after the write
            return result

    w = Worker(cfg, registry=Registry([FindDocuments(), ReadDocument(), ExtractFields(), CreateThenOutage()]))
    state = w.start(HAPPY)
    assert state.status == FinalStatus.PARTIAL and state.verification.verdict == "inconclusive"
