"""The failure matrix: every user-visible scenario, end to end against the real company app.

Each test drives the Worker the way the CLI does (start, then answer questions) and checks the final
status, what was asked, and what the company app actually contains afterwards.
"""

import time

import pytest

from tests.conftest import ACME_1057
from worker.agent.executor import Worker
from worker.config import load_config
from worker.safety.policy import approval_reason
from worker.schemas import FinalStatus
from worker.tools.base import Registry
from worker.tools.company_app import AppCreate
from worker.tools.extract import ExtractFields
from worker.tools.files import FindDocuments, ReadDocument

HAPPY = "Find the latest invoice from Acme Corp, extract amount and due date, enter it, confirm"
NEEDS = FinalStatus.NEEDS_INPUT


def drive(w, request, *answers, expect_questions=None):
    """Start a task and give `answers` one by one; every answer must be awaited by a question."""
    state = w.start(request)
    asked = []
    for text in answers:
        assert state.status == NEEDS, f"expected a question before answering {text!r}: {state.reason}"
        asked.append(state.pending)
        state = w.answer(state.task_id, text)
    if expect_questions is not None:
        assert [p.kind for p in asked] == expect_questions
    return state, asked


def events(w, state, name):
    return [e for e in w.store.read_trace(state.task_id) if e["event"] == name]


# --- policy ---------------------------------------------------------------------------------

def test_policy():
    cfg = load_config(env_file=None)
    inv = {**ACME_1057}
    assert approval_reason("app_create", {"invoice": inv}, cfg) is None
    assert "threshold" in approval_reason("app_create", {"invoice": {**inv, "amount": "10000.00"}}, cfg)
    assert "not USD" in approval_reason("app_create", {"invoice": {**inv, "currency": "EUR"}}, cfg)
    assert "overwrites" in approval_reason("app_create", {"invoice": inv, "on_conflict": "update"}, cfg)
    assert "record #3" in approval_reason("app_update", {"id": 3, "changes": {"status": "paid"}}, cfg)
    assert approval_reason("app_delete", {"id": 3}, cfg) == "unrecognised write action"


# --- the matrix -----------------------------------------------------------------------------

def test_happy_path(cfg, app_server):
    w = Worker(cfg)
    state, _ = drive(w, HAPPY, expect_questions=[])
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert state.verification.verdict == "verified"
    [rec] = app_server.invoices()
    assert (rec["invoice_number"], rec["amount"], rec["due_date"]) == ("INV-1057", "4250.00", "2026-10-28")
    assert "SUCCESS" in (cfg.paths.runs_dir / state.task_id / "report.md").read_text(encoding="utf-8")


def test_no_vendor_is_asked(cfg, app_server):
    state, asked = drive(Worker(cfg), "Process the latest invoice", "Acme Corp", expect_questions=["field"])
    assert asked[0].field == "vendor"
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert app_server.invoices()[0]["invoice_number"] == "INV-1057"


def test_ambiguous_vendor_is_asked(cfg, app_server):
    state, asked = drive(Worker(cfg), "Process the latest invoice from Acme", "Acme Corp",
                         expect_questions=["choice"])
    assert [o.label for o in asked[0].options] == ["Acme Corp", "Acme Industries", "Abort"]
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert app_server.invoices()[0]["invoice_number"] == "INV-1057"


def test_missing_due_date_is_asked_then_entered_without_one(cfg, app_server):
    state, asked = drive(Worker(cfg), "Process the latest invoice from Initech", "yes", expect_questions=["choice"])
    assert "missing due date" in asked[0].question
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert app_server.invoices()[0]["due_date"] is None
    assert state.facts["accepted_issues"]


def test_totals_mismatch_abort_writes_nothing(cfg, app_server):
    state, asked = drive(Worker(cfg), "Process the latest invoice from Umbrella Supplies", "abort")
    assert "subtotal 2000.00 + tax 160.00 = 2160.00, but the stated total is 2260.00" in asked[0].question
    assert state.status == FinalStatus.FAILED and state.reason == "aborted by the user"
    assert app_server.invoices() == []


@pytest.mark.parametrize("answer, status, records", [("abort", FinalStatus.FAILED, []),
                                                     ("1", FinalStatus.SUCCESS, ["SL-120"])])
def test_corrupt_latest_document_is_never_skipped_silently(cfg, app_server, answer, status, records):
    state, asked = drive(Worker(cfg), "Process the latest invoice from Stark", answer)
    assert "stark_SL-131.pdf" in asked[0].question and "cannot be read" in asked[0].question
    assert state.status == status, state.reason
    assert [r["invoice_number"] for r in app_server.invoices()] == records


def test_invoices_sharing_the_latest_date_are_asked_about(cfg, app_server):
    for number in ("TC-201", "TC-202"):
        (cfg.paths.documents_dir / f"tie_co_{number}.txt").write_text(
            f"From: Tie Co\nInvoice Number: {number}\nInvoice Date: 2026-10-01\nDue Date: 2026-10-31\n"
            "Total Due: USD 100.00\n", encoding="utf-8")
    w = Worker(cfg)
    state = w.start("Process the latest invoice from Tie Co")
    assert state.status == NEEDS and state.pending.kind == "choice"
    assert "2 invoices from Tie Co share the latest date 2026-10-01" in state.pending.question
    assert [o.label for o in state.pending.options] == ["TC-201", "TC-202", "Abort"]
    assert app_server.invoices() == []  # nothing is written while it asks

    state = w.answer(state.task_id, "TC-202")  # the person's choice is not mistaken for an older invoice
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert [r["invoice_number"] for r in app_server.invoices()] == ["TC-202"]


def test_unknown_vendor_fails_and_lists_vendors(cfg, app_server):
    state, _ = drive(Worker(cfg), "Process the latest invoice from Company X", expect_questions=[])
    assert state.status == FinalStatus.FAILED
    assert "not_found" in state.reason and "Acme Corp" in state.reason
    assert app_server.invoices() == []


def test_transient_503_is_retried(cfg, app_server):
    app_server.fault("create", "error", count=1)
    w = Worker(cfg)
    state, _ = drive(w, HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert state.plan.steps[3].attempts == 2
    assert [e["after"] for e in events(w, state, "retry")] == ["http_5xx"]
    assert len(app_server.invoices()) == 1


def test_app_down_fails_after_bounded_retries(cfg, app_server):
    cfg.app.base_url = "http://127.0.0.1:9"  # nothing listens here
    w = Worker(cfg)
    state, _ = drive(w, HAPPY)
    assert state.status == FinalStatus.FAILED and "connection" in state.reason
    assert state.plan.steps[3].attempts == cfg.budgets.max_retries
    assert len(events(w, state, "retry")) == cfg.budgets.max_retries - 1


def test_commit_then_500_is_confirmed_by_read_back(cfg, app_server):
    app_server.fault("create", "commit_then_500")
    w = Worker(cfg)
    state, _ = drive(w, HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert "read-back" in state.facts["write_outcome"]
    assert events(w, state, "read_back")[0]["confirmed"] is True
    assert len(app_server.invoices()) == 1


def test_slow_write_beyond_timeout_creates_no_duplicate(cfg, app_server):
    cfg.budgets.tool_timeout_s = 0.5
    app_server.fault("create", "slow", seconds=1.5)
    t0 = time.monotonic()
    w = Worker(cfg)
    state, _ = drive(w, HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert [e["after"] for e in events(w, state, "retry")] == ["timeout"]
    time.sleep(max(0.0, 2.0 - (time.monotonic() - t0)))  # let the slow request finish server-side
    assert len(app_server.invoices()) == 1  # it replayed via the idempotency key


def test_already_entered_is_not_written_again(cfg, app_server):
    app_server.create(**ACME_1057)
    state, _ = drive(Worker(cfg), HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert state.writes[0]["changed"] is False and "already present" in state.writes[0]["outcome"]
    assert len(app_server.invoices()) == 1


def test_conflicting_record_needs_choice_and_approval(cfg, app_server):
    app_server.create(**{**ACME_1057, "amount": "999.00"})
    w = Worker(cfg)
    state, asked = drive(w, HAPPY, "1", expect_questions=["choice"])
    assert "on file '999.00'" in asked[0].question
    assert state.status == NEEDS and state.pending.kind == "approval"
    assert "overwrites an existing record" in state.pending.question
    assert app_server.invoices()[0]["amount"] == "999.00"  # nothing changed while waiting

    state = w.answer(state.task_id, "approve")
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert app_server.invoices()[0]["amount"] == "4250.00"


def test_drift_is_caught_by_the_verifier(cfg, app_server):
    app_server.fault("create", "drift")
    state, _ = drive(Worker(cfg), HAPPY)
    assert state.status == FinalStatus.FAILED and state.verification.verdict == "mismatch"
    assert "stored amount" in state.reason and "manual review" in state.reason
    assert state.writes[0]["outcome"] == "created"  # the app claimed success


@pytest.mark.parametrize("answer, status, written", [("deny", FinalStatus.FAILED, 0),
                                                     ("approve", FinalStatus.SUCCESS, 1)])
def test_amount_above_threshold_needs_approval(cfg, app_server, answer, status, written):
    state, asked = drive(Worker(cfg), "Process the latest invoice from Zenith Traders", answer,
                         expect_questions=["approval"])
    assert "18500.00 is at or above the approval threshold 10000.00" in asked[0].question
    assert state.status == status, state.reason
    assert len(app_server.invoices()) == written
    if answer == "deny":
        assert state.reason == "approval denied; no changes made by that step"


def test_approval_does_not_carry_over_to_changed_arguments(cfg, app_server):
    app_server.create(**{"vendor": "Zenith Traders", "invoice_number": "ZT-0912", "amount": "100.00",
                         "currency": "USD", "invoice_date": "2026-10-02"})
    w = Worker(cfg)
    state, asked = drive(w, "Process the latest invoice from Zenith Traders", "approve", "1", "approve",
                         expect_questions=["approval", "choice", "approval"])
    assert "overwrites" not in asked[0].question and "overwrites" in asked[2].question
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert app_server.invoices()[0]["amount"] == "18500.00"


def _crashing(tool_cls):
    class Crashing(tool_cls):
        def run(self, args, ctx):
            super().run(args, ctx)
            raise KeyboardInterrupt  # the process dies right after the side effect happened

    return Crashing()


def test_crash_after_write_resumes_without_duplicate(cfg, app_server):
    reg = Registry([FindDocuments(), ReadDocument(), ExtractFields(), _crashing(AppCreate)])
    with pytest.raises(KeyboardInterrupt):
        Worker(cfg, registry=reg).start(HAPPY)
    w = Worker(cfg)
    [state] = w.store.recent()
    assert state.status is None and state.plan.steps[3].status == "running"
    assert len(app_server.invoices()) == 1

    state = w.resume(state.task_id)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert len(app_server.invoices()) == 1
    assert events(w, state, "resume_step")[0]["step"] == "s4"
    assert any("interrupted" in n for n in state.notes)
    # recognised as this task's own write, not reported as "already present"
    assert [e["verdict"] for e in events(w, state, "write_reconciled")] == ["landed"]
    assert state.writes[0]["outcome"].startswith("created by an earlier attempt") and state.writes[0]["changed"]


def test_unsupported_request_is_refused_honestly(cfg, app_server):
    state, _ = drive(Worker(cfg), "Book me a flight to Delhi", expect_questions=[])
    assert state.status == FinalStatus.FAILED and "not a task I can do" in state.reason
    assert state.plan is None and app_server.invoices() == []


def test_step_budget_stops_the_task(cfg, app_server):
    cfg.budgets.max_steps = 4
    state, _ = drive(Worker(cfg), "Process the latest invoice from Umbrella Supplies", "1")
    assert state.status == FinalStatus.FAILED and "step budget" in state.reason
    assert app_server.invoices() == []


# --- currencies -----------------------------------------------------------------------------

def _tokyo_invoice(cfg, total_line):
    (cfg.paths.documents_dir / "tokyo_TP-2001.txt").write_text(
        "From: Tokyo Parts KK\nInvoice Number: TP-2001\nInvoice Date: 2026-10-01\nDue Date: 2026-10-31\n"
        f"{total_line}\n", encoding="utf-8")


def test_foreign_currency_is_kept_and_needs_approval(cfg, app_server):
    _tokyo_invoice(cfg, "Total Due: JPY 425,000.00")
    state, asked = drive(Worker(cfg), "Process the latest invoice from Tokyo Parts", "approve",
                         expect_questions=["approval"])
    assert "currency JPY is not USD" in asked[0].question
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert app_server.invoices()[0]["currency"] == "JPY"


def test_shared_currency_symbol_is_asked_never_guessed(cfg, app_server):
    _tokyo_invoice(cfg, "Total Due: ¥425,000.00")
    state, asked = drive(Worker(cfg), "Process the latest invoice from Tokyo Parts", "JPY", "approve",
                         expect_questions=["choice", "approval"])
    assert "could be CNY, JPY" in asked[0].question
    assert [o.label.split(":")[0] for o in asked[0].options] == ["Enter it in CNY", "Enter it in JPY", "Abort"]
    assert "currency JPY is not USD" in asked[1].question
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert app_server.invoices()[0]["currency"] == "JPY"


def test_unrecognised_currency_writes_nothing(cfg, app_server):
    _tokyo_invoice(cfg, "Total Due: Ksh 425,000.00\nCurrency: Ksh")
    state, _ = drive(Worker(cfg), "Process the latest invoice from Tokyo Parts", expect_questions=[])
    assert state.status == FinalStatus.FAILED and "'Ksh' is not a currency" in state.reason
    assert app_server.invoices() == []
