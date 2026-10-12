"""Invoice field extraction.

Extractors only *locate* values: they return verbatim snippets from the document. Turning snippets
into typed values, checking that every snippet really appears in the document (grounding), and
validating the result is done here in plain code, the same way for every extractor.
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from worker.domain import (
    detect_currency,
    display_vendor,
    grounded,
    money_str,
    parse_date,
    parse_money,
)
from worker.schemas import Option, ToolResult
from worker.tools.base import USER_ONLY, Tool, ToolContext


class Extraction(BaseModel):
    """Verbatim snippets exactly as they appear in the document (null when absent)."""

    vendor: str | None = None
    invoice_number: str | None = None
    invoice_date: str | None = None
    due_date: str | None = None
    subtotal: str | None = None
    tax: str | None = None
    total: str | None = None
    currency: str | None = None


_DATE = (r"(\d{4}-\d{2}-\d{2}|\d{1,2}[/.-]\d{1,2}[/.-]\d{4}"
         r"|[A-Za-z]{3,9}\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}"
         r"|\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,9}\.?,?\s+\d{4})")
_INVOICE_DATE = re.compile(r"(?:invoice\s+date|bill\s+date|date\s+of\s+issue|issue\s+date|dated)\s*[:\-]?\s*" + _DATE, re.I)
_DUE_DATE = re.compile(r"(?:due\s+date|payment\s+due|due\s+by|due\s+on)\s*[:\-]?\s*" + _DATE, re.I)
_NUMBER = re.compile(r"invoice\s*(?:number|no\.?|num\.?|#)\s*[:#]?\s*([A-Z0-9][A-Z0-9\-/]*\d[A-Z0-9\-/]*)", re.I)
_VENDOR_LABEL = re.compile(r"^(?:from|vendor|supplier|seller|bill(?:ed)?\s+from)\s*:\s*(.+)$", re.I)
_AMOUNT = re.compile(r"\d[\d,]*\.\d{2}")
_CURRENCY_TOKEN = re.compile(r"\b(?:USD|EUR|GBP|INR)\b|[$€£₹]", re.I)
_TOTAL_LABELS = [r"total\s+due", r"amount\s+due", r"balance\s+due", r"grand\s+total", r"total\s+amount", r"total"]
_SUBTOTAL = re.compile(r"^sub\s*-?\s*total\b", re.I)
_TAX = re.compile(r"^(?:sales\s+)?(?:tax|vat|gst)\b", re.I)


def _labelled_amount(lines: list[str], label: re.Pattern) -> tuple[str | None, str]:
    for line in lines:
        if label.match(line):
            amounts = _AMOUNT.findall(line)
            if amounts:
                return amounts[-1], line
    return None, ""


def rules_extract(text: str) -> Extraction:
    """Deterministic extractor for common invoice layouts. Also the fallback when no model is available."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    ext = Extraction()
    for ln in lines:
        m = _VENDOR_LABEL.match(ln)
        if m:
            ext.vendor = m.group(1).strip()
            break
    else:
        ext.vendor = lines[0] if lines else None
    if m := _NUMBER.search(text):
        ext.invoice_number = m.group(1)
    if m := _INVOICE_DATE.search(text):
        ext.invoice_date = m.group(1)
    if m := _DUE_DATE.search(text):
        ext.due_date = m.group(1)
    ext.subtotal, _ = _labelled_amount(lines, _SUBTOTAL)
    ext.tax, _ = _labelled_amount(lines, _TAX)
    for label in _TOTAL_LABELS:
        total, line = _labelled_amount(lines, re.compile(rf"^{label}\b", re.I))
        if total:
            ext.total = total
            if m := _CURRENCY_TOKEN.search(line):
                ext.currency = m.group(0)
            break
    return ext


def finalize(ext: Extraction, text: str, default_currency: str):
    """Ground, parse and validate an extraction.

    Returns (fields, evidence, hard_issues, soft_issues, notes). Hard issues make the extraction
    unusable; soft issues need a human decision before anything is written.
    """
    evidence = {k: v for k, v in ext.model_dump().items() if v}
    hard, soft, notes = [], [], []
    for key, snippet in evidence.items():
        if not grounded(snippet, text):
            hard.append(f"{key} value {snippet!r} does not appear in the document")
    if hard:
        return {}, evidence, hard, soft, notes

    fields: dict[str, Any] = {}
    for key in ("vendor", "invoice_number", "total", "invoice_date"):
        if not evidence.get(key):
            hard.append(f"{key.replace('_', ' ')} not found")
    if hard:
        return {}, evidence, hard, soft, notes

    fields["vendor"] = display_vendor(ext.vendor)
    fields["invoice_number"] = ext.invoice_number.strip().upper()
    try:
        amount = parse_money(ext.total)
        if amount <= 0:
            hard.append(f"total {amount} is not positive")
        fields["amount"] = money_str(amount)
    except ValueError as exc:
        hard.append(f"total unreadable: {exc}")
    try:
        inv_date = parse_date(ext.invoice_date)
        fields["invoice_date"] = inv_date.isoformat()
    except ValueError as exc:
        hard.append(f"invoice date unreadable: {exc}")
        inv_date = None
    if hard:
        return {}, evidence, hard, soft, notes

    currency = detect_currency(ext.currency, ext.total)
    if currency is None:
        currency = default_currency
        notes.append(f"no currency stated on the invoice; assumed {default_currency}")
    fields["currency"] = currency

    fields["due_date"] = None
    if ext.due_date:
        try:
            due = parse_date(ext.due_date)
            fields["due_date"] = due.isoformat()
            if inv_date and due < inv_date:
                soft.append(f"due date {due} is before the invoice date {inv_date}")
        except ValueError as exc:
            soft.append(f"due date unreadable: {exc}")
    else:
        soft.append("missing due date (no due date or payment terms on the invoice)")

    if ext.subtotal and ext.tax:
        try:
            sub, tax = parse_money(ext.subtotal), parse_money(ext.tax)
            if sub + tax != Decimal(fields["amount"]):
                soft.append(f"subtotal {sub} + tax {tax} = {sub + tax}, but the stated total is {fields['amount']}")
        except ValueError:
            notes.append("subtotal/tax present but unreadable; arithmetic check skipped")
    return fields, evidence, hard, soft, notes


class ExtractFields(Tool):
    name = "extract_fields"
    description = ("Extract vendor, invoice number, amount, currency, invoice date and due date from "
                   "invoice text, then validate them against the text.")
    outputs = {"fields": "invoice fields: vendor, invoice_number, amount, currency, invoice_date, due_date",
               "extractor": "which extractor produced the values", "issues": "accepted soft issues"}

    class Args(BaseModel):
        model_config = ConfigDict(extra="forbid")
        text: str = Field(min_length=1, description="document text from read_document")
        accept_issues: bool = Field(False, description="proceed despite validation issues",
                                    json_schema_extra=USER_ONLY)

    def run(self, args: Args, ctx: ToolContext) -> ToolResult:
        ext, extractor, notes = self._extract(args.text, ctx)
        fields, evidence, hard, soft, more_notes = finalize(ext, args.text, ctx.cfg.safety.default_currency)
        notes += more_notes
        if hard:
            return ToolResult.fail("extraction_failed", "; ".join(hard))
        if soft and not args.accept_issues:
            summary = f"{fields['vendor']} {fields['invoice_number']}, {fields['amount']} {fields['currency']}"
            return ToolResult.ask(
                "The invoice has issues that need a decision:\n- " + "\n- ".join(soft),
                [Option(label=f"Proceed anyway and enter {summary}", args={"accept_issues": True})],
            )
        return ToolResult.ok(
            data={"fields": fields, "extractor": extractor, "issues": soft},
            facts={"invoice": fields, "evidence": evidence, "extractor": extractor,
                   "accepted_issues": soft, "extraction_notes": notes},
        )

    def _extract(self, text: str, ctx: ToolContext) -> tuple[Extraction, str, list[str]]:
        return rules_extract(text), "rules", []
