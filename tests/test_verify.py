"""The verifier trusts nothing the run reported: each check is broken on purpose and must be caught."""

import shutil

import pytest

from tests.conftest import ACME_1057
from worker.agent.executor import Worker
from worker.agent.report import render
from worker.agent.verifier import verify_invoice_entry
from worker.schemas import FinalStatus

HAPPY = "Find the latest invoice from Acme Corp, extract amount and due date, enter it, confirm"


@pytest.fixture
def done(cfg, app_server):
    """A successfully completed happy-path task."""
    state = Worker(cfg).start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    return state


def failed(v):
    return {c.name for c in v.failed_checks}


def test_verified_after_a_real_run(cfg, done):
    v = verify_invoice_entry(done, cfg)
    assert v.verdict == "verified" and not v.failed_checks
    names = {c.name for c in v.checks}
    assert {"document shows total", "no newer readable invoice from this vendor", "exactly one record",
            "stored amount", "stored due_date"} <= names


def test_missing_record(cfg, app_server, done):
    app_server.reset()
    v = verify_invoice_entry(done, cfg)
    assert v.verdict == "missing" and "record exists in the company app" in failed(v)


def test_changed_record_is_a_mismatch(cfg, app_server, done):
    app_server.reset()
    app_server.create(**{**ACME_1057, "amount": "4249.00"})
    v = verify_invoice_entry(done, cfg)
    assert v.verdict == "mismatch" and failed(v) == {"stored amount"}


def test_case_variant_duplicate_is_caught(cfg, app_server, done):
    app_server.create(**{**ACME_1057, "invoice_number": "inv-1057"})
    v = verify_invoice_entry(done, cfg)
    assert v.verdict == "duplicate" and "exactly one record" in failed(v)


def test_evidence_must_still_be_in_the_source(cfg, done):
    doc = cfg.paths.documents_dir / "acme_corp_INV-1057.pdf"
    shutil.copy(cfg.paths.documents_dir / "acme_corp_INV-1041.pdf", doc)  # the file changed under us
    v = verify_invoice_entry(done, cfg)
    assert v.verdict == "mismatch" and "document shows total" in failed(v)


def test_source_gone_is_a_failed_check(cfg, done):
    (cfg.paths.documents_dir / "acme_corp_INV-1057.pdf").unlink()
    v = verify_invoice_entry(done, cfg)
    assert v.verdict == "mismatch" and "source document re-read" in failed(v)


def test_newer_invoice_from_the_same_vendor_is_caught(cfg, done):
    text = (cfg.paths.documents_dir / "acme_industries_AI-7781.txt").read_text(encoding="utf-8")
    newer = text.replace("ACME INDUSTRIES", "ACME CORP").replace("AI-7781", "INV-1099").replace("2026-09-30", "2026-10-05")
    (cfg.paths.documents_dir / "acme_corp_INV-1099.txt").write_text(newer, encoding="utf-8")
    v = verify_invoice_entry(done, cfg)
    assert v.verdict == "mismatch" and failed(v) == {"no newer readable invoice from this vendor"}


def test_unreachable_app_is_inconclusive(cfg, done):
    cfg.app.base_url = "http://127.0.0.1:9"
    v = verify_invoice_entry(done, cfg)
    assert v.verdict == "inconclusive" and "company app readable" in failed(v)


def test_nothing_extracted_is_missing(cfg, done):
    done.facts.pop("invoice")
    assert verify_invoice_entry(done, cfg).verdict == "missing"


# --- report ---------------------------------------------------------------------------------

def test_report_for_a_paused_task_says_how_to_answer(cfg, app_server):
    state = Worker(cfg).start("Process the latest invoice from Acme")
    md = render(state, cfg, cfg.paths.runs_dir / state.task_id / "trace.jsonl")
    assert "## Waiting for input" in md and "1. Acme Corp" in md and "3. Abort" in md
    assert f"worker answer {state.task_id}" in md


def test_report_shows_failed_checks_and_decisions(cfg, app_server):
    w = Worker(cfg)
    state = w.answer(w.start("Process the latest invoice from Initech").task_id, "1")
    assert state.status == FinalStatus.SUCCESS, state.reason
    state.verification.checks[0].passed = False
    state.verification.checks[0].note = "a | b\nc"
    md = render(state, cfg, cfg.paths.runs_dir / state.task_id / "trace.jsonl")
    assert "| ✗ |" in md and "a \\| b c" in md  # table-safe cells
    assert "accepted issue: missing due date" in md and "→ answered: Proceed anyway" in md
