"""Each tool in isolation, against the real documents folder and the real company app."""

import json
from types import SimpleNamespace

import httpx
import pytest

from tests.conftest import ACME_1057
from worker.config import ROOT
from worker.tools.base import ToolContext, default_registry
from worker.tools.company_app import request
from worker.tools.extract import Extraction, finalize, rules_extract, same_value
from worker.tools.files import load_text

REG = default_registry()
TRUTH = json.loads((ROOT / "data" / "ground_truth.json").read_text(encoding="utf-8"))


@pytest.fixture
def ctx(cfg):
    with httpx.Client(base_url=cfg.app.base_url, timeout=cfg.budgets.tool_timeout_s) as client:
        yield ToolContext(cfg=cfg, http=client)


def run(name, ctx, **args):
    tool = REG.get(name)
    return tool.run(tool.Args.model_validate(args), ctx)


# --- find_documents -------------------------------------------------------------------------

def test_find_picks_latest_by_invoice_date(ctx):
    r = run("find_documents", ctx, query="Acme Corp")
    assert r.status == "ok" and r.data["invoice_number"] == "INV-1057"


def test_find_asks_when_vendor_is_ambiguous(ctx):
    r = run("find_documents", ctx, query="acme")
    assert r.status == "needs_input"
    assert [o.label for o in r.options] == ["Acme Corp", "Acme Industries"]
    again = run("find_documents", ctx, **{"query": "acme", **r.options[1].args})
    assert again.data["invoice_number"] == "AI-7781"


def test_find_unknown_vendor_lists_known_vendors(ctx):
    r = run("find_documents", ctx, query="Company X")
    assert r.status == "error" and r.error.type == "not_found" and not r.error.retryable
    assert "Globex Ltd" in r.error.message


def test_find_never_silently_skips_an_unreadable_candidate(ctx):
    r = run("find_documents", ctx, query="Stark")
    assert r.status == "needs_input" and "stark_SL-131.pdf" in r.question
    ok = run("find_documents", ctx, query="Stark", **r.options[0].args)
    assert ok.data["invoice_number"] == "SL-120"
    assert ok.facts["selection"]["ignored_unreadable"] == ["stark_SL-131.pdf"]


def test_find_specific_invoice_number(ctx):
    r = run("find_documents", ctx, query="Acme Corp", invoice_number="inv-1041")
    assert r.data["path"] == "acme_corp_INV-1041.pdf"


# --- read_document --------------------------------------------------------------------------

def test_read_pdf(ctx):
    r = run("read_document", ctx, path="acme_corp_INV-1057.pdf")
    assert r.status == "ok" and "INV-1057" in r.data["text"]


@pytest.mark.parametrize("path", ["../../../etc/passwd", "/etc/passwd", "nope.pdf"])
def test_read_rejects_paths_outside_folder_or_missing(ctx, path):
    r = run("read_document", ctx, path=path)
    assert r.status == "error" and r.error.type == "invalid_input"


def test_read_corrupt_pdf_is_a_clean_error(ctx):
    r = run("read_document", ctx, path="stark_SL-131.pdf")
    assert r.status == "error" and r.error.type == "unreadable" and not r.error.retryable


def test_read_enforces_size_limit(ctx):
    ctx.cfg.limits.max_document_bytes = 100
    r = run("read_document", ctx, path="acme_corp_INV-1057.pdf")
    assert r.status == "error" and "limit" in r.error.message


# --- extraction -----------------------------------------------------------------------------

@pytest.mark.parametrize("filename", sorted(TRUTH))
def test_rules_extractor_matches_ground_truth(cfg, filename):
    text = load_text(cfg.paths.documents_dir / filename, cfg)
    fields, _, hard, soft, _, choices = finalize(rules_extract(text), text, "USD")
    expected = {k: v for k, v in TRUTH[filename].items() if k not in ("case", "issues")}
    assert not hard and not choices
    assert fields == expected
    assert bool(soft) == bool(TRUTH[filename]["issues"])


def test_ungrounded_values_are_rejected():
    text = "ACME CORP\nInvoice Number: INV-1\nInvoice Date: 2026-01-02\nTotal Due: USD 10.00"
    ext = Extraction(vendor="ACME CORP", invoice_number="INV-1", invoice_date="2026-01-02", total="99.00")
    _, _, hard, _, _, _ = finalize(ext, text, "USD")
    assert hard and "99.00" in hard[0]


INVOICE = "From: Tokyo Parts KK\nInvoice Number: TP-1\nInvoice Date: 2026-10-01\nDue Date: 2026-10-31\n"


@pytest.mark.parametrize("total_line, currency", [
    ("Total Due: JPY 425,000.00", "JPY"),
    ("Total Due: 425,000.00 CHF", "CHF"),
    ("Total Due: 425,000.00\nCurrency: SEK", "SEK"),
    ("Total Due: HK$ 425,000.00", "HKD"),
    ("Balance Due: $425,000.00", "USD"),  # "$" alone: the default currency, with a note
])
def test_any_stated_currency_is_kept(total_line, currency):
    text = INVOICE + total_line
    fields, _, hard, soft, notes, choices = finalize(rules_extract(text), text, "USD")
    assert (fields["currency"], hard, soft, choices) == (currency, [], [], [])
    assert bool(notes) == (currency == "USD")


def test_shared_symbol_without_the_default_needs_a_choice():
    text = INVOICE + "Total Due: ¥425,000.00"
    fields, _, hard, soft, _, choices = finalize(rules_extract(text), text, "USD")
    assert fields["currency"] is None and not hard and choices == ["CNY", "JPY"]
    assert "could be CNY, JPY" in soft[0]
    assert finalize(rules_extract(text), text, "USD", currency="JPY")[0]["currency"] == "JPY"


def test_no_currency_is_asked_and_an_unknown_one_is_refused():
    text = INVOICE + "Total Due: 4,250.00"
    fields, _, hard, soft, _, _ = finalize(rules_extract(text), text, "USD")
    assert fields["currency"] == "USD" and not hard and "it would be entered as USD" in soft[0]

    text = INVOICE + "Total Due: Ksh 5,000.00\nCurrency: Ksh"
    _, _, hard, _, _, _ = finalize(rules_extract(text), text, "USD")
    assert hard and "'Ksh' is not a currency" in hard[0]


def test_currency_snippets_agree_when_they_can_mean_the_same():
    assert same_value("currency", "$", "USD") and same_value("currency", "¥", "JPY")
    assert not same_value("currency", "USD", "EUR")


def test_hash_before_the_invoice_number_is_the_same_number():
    assert same_value("invoice_number", "#GX-2210", "gx-2210")
    assert not same_value("invoice_number", "GX-2210", "GX-2211")
    text = (ROOT / "data" / "invoices" / "globex_GX-2210.txt").read_text(encoding="utf-8")
    ext = rules_extract(text).model_copy(update={"invoice_number": "#GX-2210"})
    fields, _, hard, _, _, _ = finalize(ext, text, "USD")
    assert not hard and fields["invoice_number"] == "GX-2210"


@pytest.mark.parametrize("total", ["KWD 1,234.567", "EUR 1.234,56", "EUR 1.000,00"])
def test_amounts_that_do_not_fit_cents_are_refused_not_rounded(total):
    text = INVOICE + f"Total Due: {total}"
    assert rules_extract(text).total is None  # the rules never take part of a number
    ext = Extraction(vendor="Tokyo Parts KK", invoice_number="TP-1", invoice_date="2026-10-01", total=total)
    _, _, hard, _, _, _ = finalize(ext, text, "USD")  # a model's snippet is refused too
    assert hard and "not a plain amount" in hard[0]


def test_extract_asks_about_soft_issues_then_accepts(ctx):
    text = load_text(ctx.cfg.paths.documents_dir / "initech_IN-559.pdf", ctx.cfg)
    r = run("extract_fields", ctx, text=text)
    assert r.status == "needs_input" and "missing due date" in r.question
    ok = run("extract_fields", ctx, text=text, **r.options[0].args)
    assert ok.status == "ok" and ok.data["fields"]["due_date"] is None
    assert ok.facts["accepted_issues"]


def test_catalog_hides_user_only_args():
    cat = {t["name"]: t for t in REG.catalog()}
    assert "accept_issues" not in cat["extract_fields"]["args"]
    assert "on_conflict" not in cat["app_create"]["args"]
    assert cat["app_create"]["side_effect"] == "write"


# --- company app tools ----------------------------------------------------------------------

def test_create_then_detect_already_present(ctx, app_server):
    first = run("app_create", ctx, invoice=ACME_1057)
    assert first.data["outcome"] == "created"
    second = run("app_create", ctx, invoice=ACME_1057)
    assert second.data["outcome"].startswith("already present")
    assert len(app_server.invoices()) == 1


def test_create_conflict_asks_then_overwrites(ctx, app_server):
    app_server.create(**{**ACME_1057, "amount": "999.00"})
    r = run("app_create", ctx, invoice=ACME_1057)
    assert r.status == "needs_input" and "999.00" in r.question
    ok = run("app_create", ctx, invoice=ACME_1057, **r.options[0].args)
    assert ok.status == "ok" and app_server.invoices()[0]["amount"] == "4250.00"


def test_create_confirms_by_read_back_after_commit_then_500(ctx, app_server):
    app_server.fault("create", "commit_then_500")
    r = run("app_create", ctx, invoice=ACME_1057)
    assert r.status == "ok" and "read-back" in r.data["outcome"]
    assert len(app_server.invoices()) == 1


def test_create_transient_error_is_retryable_and_not_written(ctx, app_server):
    app_server.fault("create", "error")
    r = run("app_create", ctx, invoice=ACME_1057)
    assert r.status == "error" and r.error.retryable
    assert app_server.invoices() == []


def test_create_rejects_invalid_invoice(ctx):
    r = run("app_create", ctx, invoice={**ACME_1057, "amount": "lots"})
    assert r.status == "error" and r.error.type == "invalid_input"


def test_connect_timeout_is_a_connection_error_not_an_unknown_outcome():
    """On Windows a closed port is retried for ~2 s and surfaces as a connect timeout."""
    def refuse_slowly(request):
        raise httpx.ConnectTimeout("timed out", request=request)

    ctx = SimpleNamespace(http=httpx.Client(transport=httpx.MockTransport(refuse_slowly), base_url="http://app.test"))
    r, err = request(ctx, "GET", "/api/invoices")
    assert r is None and (err.type, err.retryable) == ("connection", True) and "connect timed out" in err.message


def test_app_down_is_a_retryable_connection_error(cfg):
    with httpx.Client(base_url="http://127.0.0.1:9", timeout=0.5) as dead:
        r = run("app_search", ToolContext(cfg=cfg, http=dead), vendor="acme")
    assert r.status == "error" and r.error.type == "connection" and r.error.retryable


def test_search_latest_and_update_is_idempotent(ctx, app_server):
    app_server.create(**{**ACME_1057, "invoice_number": "INV-1041", "invoice_date": "2026-08-14"})
    app_server.create(**ACME_1057)
    found = run("app_search", ctx, vendor="Acme Corp", pick="latest")
    assert found.data["record"]["invoice_number"] == "INV-1057"
    first = run("app_update", ctx, id=found.data["id"], changes={"status": "paid"})
    second = run("app_update", ctx, id=found.data["id"], changes={"status": "paid"})
    assert first.data["outcome"] == "updated" and second.data["outcome"].startswith("no change")


def test_update_rejects_unknown_fields(ctx):
    r = run("app_update", ctx, id=1, changes={"vendor": "Evil Corp"})
    assert r.status == "error" and r.error.type == "invalid_input"
