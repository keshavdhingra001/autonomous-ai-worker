"""Independent verification of a task's outcome.

The verifier trusts nothing the tools reported: it opens its own HTTP client, re-reads the source
document from disk, and compares what the company app actually stores with what the task meant to
write. Verdict precedence: inconclusive → missing → duplicate → mismatch → verified.
"""

from __future__ import annotations

from typing import Any

import httpx

from worker.config import Config
from worker.domain import INVOICE_FIELDS, grounded, invoice_diff, norm_invoice_number, norm_vendor
from worker.schemas import Check, TaskSpec, TaskState, Verification
from worker.tools.company_app import same_invoice
from worker.tools.files import DocumentError, load_text, resolve_document, scan_documents

READ_TRIES = 2


def read_app(cfg: Config, path: str, params: dict[str, Any] | None = None) -> tuple[int | None, Any]:
    """GET from the company app with a fresh client. Returns (status, json), or (None, error text)."""
    last = ""
    with httpx.Client(base_url=cfg.app.base_url, timeout=cfg.budgets.tool_timeout_s) as http:
        for _ in range(READ_TRIES):
            try:
                r = http.get(path, params=params)
            except httpx.HTTPError as exc:
                last = f"{type(exc).__name__}: {exc}"
                continue
            if r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                continue
            if r.status_code >= 400:
                return r.status_code, None
            try:
                return r.status_code, r.json()
            except ValueError:
                last = "response is not JSON"
    return None, last


def _unreadable(code: int | None, detail: Any) -> Check:
    return Check(name="company app readable", passed=False, note=f"{code or ''} {detail or ''}".strip())


def _verdict(checks: list[Check], *, missing: bool = False, duplicate: bool = False) -> Verification:
    if missing:
        verdict = "missing"
    elif duplicate:
        verdict = "duplicate"
    elif any(not c.passed for c in checks):
        verdict = "mismatch"
    else:
        verdict = "verified"
    return Verification(verdict=verdict, checks=checks)


def _source_checks(facts: dict[str, Any], cfg: Config) -> list[Check]:
    try:
        text = load_text(resolve_document(facts["source_path"], cfg), cfg)
    except (KeyError, DocumentError) as exc:
        return [Check(name="source document re-read", passed=False, note=str(exc))]
    return [Check(name=f"document shows {key}", passed=grounded(snippet, text), expected=snippet,
                  actual="found in the document" if grounded(snippet, text) else "not in the document")
            for key, snippet in facts.get("evidence", {}).items()]


def _requested_checks(spec: TaskSpec | None, vendor: str | None, number: str | None) -> list[Check]:
    """The invoice is from the vendor the request names, and is the invoice number it names, if any."""
    if spec is None or not spec.vendor:
        return []
    checks = [Check(name="from the requested vendor", passed=norm_vendor(spec.vendor) in norm_vendor(vendor or ""),
                    expected=spec.vendor, actual=vendor)]
    if spec.invoice_number:
        checks.append(Check(name="the requested invoice number",
                            passed=norm_invoice_number(number or "") == norm_invoice_number(spec.invoice_number),
                            expected=spec.invoice_number, actual=number))
    return checks


def _selection_checks(spec: TaskSpec | None, source_path: str | None, cfg: Config) -> list[Check]:
    """The source document is the one the request meant, read again from disk: the requested vendor,
    and the requested invoice number or else the latest invoice from that vendor."""
    docs, _ = scan_documents(cfg)
    source = next((d for d in docs if d.path == source_path), None)
    if source is None:  # _source_checks reports a document that cannot be read again
        return []
    checks = _requested_checks(spec, source.vendor, source.invoice_number)
    if spec is not None and spec.invoice_number:
        return checks
    vendor = norm_vendor(source.vendor or "")
    newer = [d for d in docs if d.vendor and norm_vendor(d.vendor) == vendor and d.invoice_date
             and d.invoice_date > (source.invoice_date or "")]
    return checks + [Check(name="no newer readable invoice from this vendor", passed=not newer,
                           expected=f"{source.invoice_number} ({source.invoice_date}) is the latest",
                           actual=", ".join(f"{d.invoice_number} ({d.invoice_date})" for d in newer) or "none newer")]


def verify_invoice_entry(state: TaskState, cfg: Config) -> Verification:
    facts = state.facts
    inv = facts.get("invoice")
    if not inv:
        return _verdict([Check(name="invoice extracted", passed=False, note="no extracted invoice")], missing=True)
    checks = _source_checks(facts, cfg) + _selection_checks(state.spec, facts.get("source_path"), cfg)

    # Query by vendor only and match the number here, so case variants count as duplicates.
    code, body = read_app(cfg, "/api/invoices", {"vendor": inv["vendor"]})
    if code is None or body is None:
        checks.append(_unreadable(code, body))
        return Verification(verdict="inconclusive", checks=checks)
    hits = [r for r in body["invoices"] if same_invoice(r, inv["vendor"], inv["invoice_number"])]
    checks.append(Check(name="record exists in the company app", passed=bool(hits),
                        expected=f"{inv['vendor']} {inv['invoice_number']}", actual=f"{len(hits)} record(s)"))
    if not hits:
        return _verdict(checks, missing=True)
    checks.append(Check(name="exactly one record", passed=len(hits) == 1, expected=1, actual=len(hits)))
    record = hits[0]
    diff = invoice_diff(inv, record)
    checks += [Check(name=f"stored {f}", passed=f not in diff, expected=inv.get(f), actual=record.get(f))
               for f in INVOICE_FIELDS]
    return _verdict(checks, duplicate=len(hits) > 1)


def _target_checks(spec: TaskSpec | None, target: dict[str, Any], cfg: Config) -> tuple[list[Check], bool]:
    """Was the selected record the one the request meant? Returns (checks, app readable)."""
    checks = _requested_checks(spec, target["vendor"], target["invoice_number"])
    if spec and spec.invoice_number:
        return checks, True
    code, body = read_app(cfg, "/api/invoices", {"vendor": target["vendor"]})
    if code is None or body is None:
        return [*checks, _unreadable(code, body)], False
    key = (target["invoice_date"], target["id"])  # the app's own order: newest invoice date, then newest id
    newer = [r for r in body["invoices"] if norm_vendor(r["vendor"]) == norm_vendor(target["vendor"])
             and (r["invoice_date"], r["id"]) > key]
    latest = Check(name="no newer record from this vendor in the app", passed=not newer,
                   expected=f"#{target['id']} {target['invoice_number']} ({target['invoice_date']}) is the latest",
                   actual=", ".join(f"#{r['id']} {r['invoice_number']} ({r['invoice_date']})" for r in newer)
                   or "none newer")
    return [*checks, latest], True


def verify_mark_paid(state: TaskState, cfg: Config) -> Verification:
    facts = state.facts
    target = facts.get("target_record")
    if not target:
        return Verification(verdict="inconclusive", checks=[Check(
            name="target record selected", passed=False,
            note="no record was selected with app_search; cannot tell which invoice was meant")])
    checks, readable = _target_checks(state.spec, target, cfg)
    if not readable:
        return Verification(verdict="inconclusive", checks=checks)
    checks.append(Check(name="the selected record is the one updated", passed=facts.get("record_id") == target["id"],
                        expected=target["id"], actual=facts.get("record_id")))

    code, record = read_app(cfg, f"/api/invoices/{target['id']}")
    if code == 404:
        checks.append(Check(name="record exists in the company app", passed=False, expected=f"#{target['id']}",
                            actual="not found"))
        return _verdict(checks, missing=True)
    if code is None or record is None:
        checks.append(_unreadable(code, record))
        return Verification(verdict="inconclusive", checks=checks)
    checks.append(Check(name="status is paid", passed=record.get("status") == "paid", expected="paid",
                        actual=record.get("status")))
    diff = invoice_diff(target, record)
    checks += [Check(name=f"{f} unchanged", passed=f not in diff, expected=target.get(f), actual=record.get(f))
               for f in INVOICE_FIELDS]
    return _verdict(checks)
