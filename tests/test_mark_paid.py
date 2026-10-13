"""The second task type, "mark an invoice as paid": only a new intent and its verifier, no executor changes."""

import httpx
import pytest

from tests.conftest import ACME_1057
from tests.fakes import FakeLLM
from tests.test_scenarios import drive, events
from worker.agent.executor import Worker
from worker.agent.understand import rules_understand
from worker.agent.verifier import verify_mark_paid
from worker.schemas import FinalStatus, TaskState

LATEST = "Mark the latest Acme Corp invoice as paid"
ACME_1041 = {**ACME_1057, "invoice_number": "INV-1041", "amount": "1200.00", "invoice_date": "2026-08-15",
             "due_date": "2026-09-14"}


@pytest.fixture
def records(app_server):
    """Two Acme Corp invoices in the app; INV-1057 is the latest."""
    old = app_server.create(**ACME_1041).json()
    new = app_server.create(**ACME_1057).json()
    return {"old": old, "new": new}


def status_of(app_server, record):
    return next(r for r in app_server.invoices() if r["id"] == record["id"])["status"]


def test_request_is_understood():
    spec = rules_understand(LATEST)
    assert (spec.intent, spec.vendor, spec.missing) == ("mark_invoice_paid", "Acme Corp", [])


def test_approved_update_marks_the_latest_invoice_paid(cfg, app_server, records):
    w = Worker(cfg)
    state = w.start(LATEST)
    assert state.status == FinalStatus.NEEDS_INPUT and state.pending.kind == "approval"
    assert f"record #{records['new']['id']}" in state.pending.question and '"paid"' in state.pending.question
    assert status_of(app_server, records["new"]) == "unpaid"  # nothing written before approval

    state = w.answer(state.task_id, "approve")
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert [s.tool for s in state.plan.steps] == ["app_search", "app_update"]
    assert state.verification.verdict == "verified" and "INV-1057" in state.reason
    assert status_of(app_server, records["new"]) == "paid"
    assert status_of(app_server, records["old"]) == "unpaid"


def test_denied_update_changes_nothing(cfg, app_server, records):
    before = app_server.invoices()
    state, _ = drive(Worker(cfg), LATEST, "deny", expect_questions=["approval"])
    assert state.status == FinalStatus.FAILED and "approval denied" in state.reason
    assert app_server.invoices() == before


def test_already_paid_still_asks_then_needs_no_change(cfg, app_server, records):
    httpx.patch(f"{app_server.url}/api/invoices/{records['new']['id']}", json={"status": "paid"}).raise_for_status()

    state, _ = drive(Worker(cfg), LATEST, "approve", expect_questions=["approval"])
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert state.writes[0]["outcome"].startswith("no change needed") and not state.writes[0]["changed"]


def test_requested_invoice_number_wins_over_latest(cfg, app_server, records):
    state, _ = drive(Worker(cfg), "Mark invoice INV-1041 from Acme Corp as paid", "approve")
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert status_of(app_server, records["old"]) == "paid"
    assert status_of(app_server, records["new"]) == "unpaid"


def test_requested_invoice_number_with_a_hash_is_found(cfg, app_server, records):
    llm = FakeLLM({"understand": [{"intent": "mark_invoice_paid", "vendor": "Acme Corp",
                                   "invoice_number": "#INV-1041"}]})
    state, _ = drive(Worker(cfg, llm=llm), "Mark invoice #INV-1041 from Acme Corp as paid", "approve")
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert state.spec.invoice_number == "INV-1041"
    assert status_of(app_server, records["old"]) == "paid"
    assert status_of(app_server, records["new"]) == "unpaid"


def test_ambiguous_vendor_is_asked_then_approved(cfg, app_server, records):
    app_server.create(**{**ACME_1057, "vendor": "Acme Industries", "invoice_number": "AI-7781"})
    state, _ = drive(Worker(cfg), "Mark the latest Acme invoice as paid", "Acme Corp", "approve",
                     expect_questions=["choice", "approval"])
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert status_of(app_server, records["new"]) == "paid"


def test_records_sharing_the_latest_date_take_the_newest_record_and_show_it(cfg, app_server):
    """Unlike documents, records with the same invoice date are not asked about: the newest record
    counts as the latest, and the approval question names it, so nothing is written unseen."""
    first = app_server.create(**{**ACME_1057, "invoice_number": "INV-2001"}).json()
    second = app_server.create(**{**ACME_1057, "invoice_number": "INV-2002"}).json()
    state, asked = drive(Worker(cfg), LATEST, "deny", expect_questions=["approval"])
    assert f"record #{second['id']}" in asked[0].question and "invoice INV-2002" in asked[0].question
    assert state.status == FinalStatus.FAILED
    assert (status_of(app_server, first), status_of(app_server, second)) == ("unpaid", "unpaid")


def test_no_matching_record_fails_cleanly(cfg, app_server):
    state = Worker(cfg).start(LATEST)
    assert state.status == FinalStatus.FAILED and "not_found" in state.reason
    assert app_server.invoices() == []


def test_update_that_fails_after_commit_is_confirmed_by_read_back(cfg, app_server, records):
    app_server.fault("update", "commit_then_500")
    w = Worker(cfg)
    state, _ = drive(w, LATEST, "approve")
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert "read-back" in state.writes[0]["outcome"]
    assert events(w, state, "read_back")[0]["confirmed"] is True
    assert status_of(app_server, records["new"]) == "paid"


def test_model_plan_that_changes_more_than_the_status_is_rejected(cfg, app_server, records):
    """Only the status may change: an over-broad plan never runs; the template does, after approval."""
    sneaky = {"steps": [
        {"id": "p1", "tool": "app_search", "args": {"vendor": "Acme Corp", "pick": "latest"}},
        {"id": "p2", "tool": "app_update", "args": {"id": {"$ref": "p1.id"},
                                                     "changes": {"status": "paid", "amount": "1.00"}}}]}
    llm = FakeLLM({"plan": [sneaky, sneaky]})
    state, asked = drive(Worker(cfg, llm=llm), LATEST, "approve")
    assert 'changes must be exactly {"status": "paid"}' in llm.prompts[1][2]  # the repair turn says why
    assert state.plan.source == "template" and 'exact change {"status": "paid"}. Approve?' in asked[0].question
    assert state.status == FinalStatus.SUCCESS, state.reason
    stored = next(r for r in app_server.invoices() if r["id"] == records["new"]["id"])
    assert (stored["status"], stored["amount"]) == ("paid", "4250.00")


# --- the verifier on its own ----------------------------------------------------------------

def _state(**facts):
    state = TaskState(task_id="t", request=LATEST, created_at="now", facts=facts)
    state.spec = rules_understand(LATEST)
    return state


def test_verifier_record_gone_is_missing(cfg, records):
    target = {**records["new"], "id": 999}
    assert verify_mark_paid(_state(target_record=target, record_id=999), cfg).verdict == "missing"


def test_verifier_unreadable_app_is_inconclusive(cfg, app_server, records):
    app_server.fault("get", "error", count=2)
    v = verify_mark_paid(_state(target_record=records["new"], record_id=records["new"]["id"]), cfg)
    assert v.verdict == "inconclusive"


def test_verifier_catches_an_unpaid_record_and_a_wrong_target(cfg, records):
    v = verify_mark_paid(_state(target_record=records["new"], record_id=records["new"]["id"]), cfg)
    assert v.verdict == "mismatch" and [c.name for c in v.failed_checks] == ["status is paid"]

    v = verify_mark_paid(_state(target_record=records["old"], record_id=records["old"]["id"]), cfg)
    assert "no newer record from this vendor in the app" in [c.name for c in v.failed_checks]


def test_verifier_without_a_selected_record_is_inconclusive(cfg):
    assert verify_mark_paid(_state(record_id=1), cfg).verdict == "inconclusive"
