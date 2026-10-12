"""Invoice field extraction.

Extractors only *locate* values: they return verbatim snippets from the document. Turning snippets
into typed values, checking that every snippet really appears in the document (grounding), and
validating the result is done here in plain code, the same way for every extractor.

With a model available, both extractors run and are merged per field: a model value that is not in
the document is never used (the rule-based value is used instead, with a note), and when both
extractors found different values the user is asked before anything is written.

An optional critic (a second model, preferably from another provider) then checks the final total,
due date and invoice number against the document. It can only add doubt: an unsupported claim
becomes a question for the user, a supported one changes nothing.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from worker.domain import (
    detect_currency,
    display_vendor,
    grounded,
    money_str,
    norm_text,
    norm_vendor,
    parse_date,
    parse_money,
)
from worker.llm.client import LLMUnavailable
from worker.llm.prompts import CriticReply, critic_prompt, extract_prompt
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


def same_value(field: str, a: str, b: str) -> bool:
    """Whether two snippets mean the same value for `field` (e.g. "4,250.00" and "USD 4,250.00")."""
    try:
        if field in ("subtotal", "tax", "total"):
            return parse_money(a) == parse_money(b)
        if field in ("invoice_date", "due_date"):
            return parse_date(a) == parse_date(b)
    except ValueError:
        pass
    if field == "vendor":
        return norm_vendor(a) == norm_vendor(b)
    if field == "currency":
        return detect_currency(a) == detect_currency(b)
    return norm_text(a) == norm_text(b)


def merge_extractions(model: Extraction, rules: Extraction, text: str) -> tuple[Extraction, list[str], list[str]]:
    """Per-field merge of a model extraction with the rule-based one. Returns (merged, notes, soft_issues)."""
    merged, notes, soft = Extraction(), [], []
    for field in Extraction.model_fields:
        m, r = getattr(model, field), getattr(rules, field)
        m_ok, r_ok = grounded(m, text), grounded(r, text)
        label = field.replace("_", " ")
        if m and not m_ok:
            notes.append(f"the model's {label} {m!r} is not in the document; "
                         + ("used the rule-based value" if r_ok else "left empty"))
            value = r if r_ok else None
        elif m_ok:
            value = m
            if r_ok and not same_value(field, m, r):
                soft.append(f"extractors disagree on the {label}: the model read {m!r}, the rules read {r!r}")
        else:
            value = r if r_ok else None
            if value:
                notes.append(f"the model found no {label}; used the rule-based value {r!r}")
        setattr(merged, field, value)
    return merged, notes, soft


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


def critic_claims(fields: dict[str, Any]) -> list[tuple[str, str]]:
    """(label, claim) pairs for the critic, stated from the finalized fields."""
    claims = [("total", f"The total amount payable is {Decimal(fields['amount']):,.2f} {fields['currency']}.")]
    if fields["due_date"]:
        due = date.fromisoformat(fields["due_date"])
        claims.append(("due date", f"The payment due date is {due:%B} {due.day}, {due.year} ({due.isoformat()})."))
    else:
        claims.append(("due date", "The invoice states no due date."))
    claims.append(("invoice number", f"The invoice number is {fields['invoice_number']}."))
    return claims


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
        ext, extractor, notes, soft = self._extract(args.text, ctx)
        fields, evidence, hard, more_soft, more_notes = finalize(ext, args.text, ctx.cfg.safety.default_currency)
        soft += more_soft
        notes += more_notes
        if hard:
            return ToolResult.fail("extraction_failed", "; ".join(hard))
        doubts, critic_notes, critic = self._critique(fields, args.text, extractor, ctx)
        soft += doubts
        notes += critic_notes
        if soft and not args.accept_issues:
            summary = f"{fields['vendor']} {fields['invoice_number']}, {fields['amount']} {fields['currency']}"
            return ToolResult.ask(
                "The invoice has issues that need a decision:\n- " + "\n- ".join(soft),
                [Option(label=f"Proceed anyway and enter {summary}", args={"accept_issues": True})],
            )
        return ToolResult.ok(
            data={"fields": fields, "extractor": extractor, "issues": soft},
            facts={"invoice": fields, "evidence": evidence, "extractor": extractor,
                   "accepted_issues": soft, "extraction_notes": notes, "critic": critic},
        )

    def _extract(self, text: str, ctx: ToolContext) -> tuple[Extraction, str, list[str], list[str]]:
        """(extraction, extractor label, notes, soft issues)."""
        rules = rules_extract(text)
        if ctx.llm is None or not ctx.llm.available("extract"):
            return rules, "rules", [], []
        try:
            model, provider = ctx.llm.complete_json("extract", *extract_prompt(text), Extraction)
        except LLMUnavailable as exc:
            return rules, "rules", [f"model unavailable for extraction ({exc}); used the rule-based extractor"], []
        merged, notes, soft = merge_extractions(model, rules, text)
        return merged, f"llm:{provider}", notes, soft

    def _critique(self, fields: dict[str, Any], text: str, extractor: str,
                  ctx: ToolContext) -> tuple[list[str], list[str], dict | None]:
        """(soft issues, notes, record for the report). Unsupported claims become soft issues."""
        if not ctx.cfg.llm.critic_enabled:
            return [], [], None
        if ctx.llm is None or not ctx.llm.available("critic"):
            return [], ["critic enabled but no critic model available; values not double-checked"], None
        claims = critic_claims(fields)
        avoid = extractor.removeprefix("llm:") if extractor.startswith("llm:") else None
        try:
            reply, provider = ctx.llm.complete_json("critic", *critic_prompt(text, [c for _, c in claims]),
                                                    CriticReply, avoid=avoid)
        except LLMUnavailable as exc:
            return [], [f"critic unavailable ({exc}); values not double-checked"], None
        verdicts = {v.id: v for v in reply.claims}
        soft, notes, record = [], [], []
        for i, (label, claim) in enumerate(claims, 1):
            v = verdicts.get(i)
            reason = " ".join(v.reason.split())[:200] if v else ""
            record.append({"claim": claim, "supported": v.supported if v else None, "reason": reason})
            if v is None:
                notes.append(f"critic gave no verdict on the {label}")
            elif not v.supported:
                soft.append(f"critic doubts the {label}" + (f": {reason}" if reason else ""))
        return soft, notes, {"provider": provider, "verdicts": record}
