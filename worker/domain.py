"""Deterministic parsing and comparison helpers for invoice data.

One place for money/date/vendor normalisation so the extractor, the tools and the verifier can
never disagree about what "the same value" means. Money is always Decimal, never float.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

CENT = Decimal("0.01")

_CURRENCY_MARKERS = [
    ("USD", re.compile(r"\busd\b|\$")),
    ("EUR", re.compile(r"\beur\b|€")),
    ("GBP", re.compile(r"\bgbp\b|£")),
    ("INR", re.compile(r"\binr\b|₹|\brs\.?\s*\d")),
]


def norm_vendor(name: str) -> str:
    """Comparison key for vendor names: case, punctuation and spacing are ignored."""
    return " ".join(re.sub(r"[^0-9a-z]+", " ", name.lower()).split())


def display_vendor(name: str) -> str:
    name = " ".join(name.split()).strip(" .,:;")
    return name.title() if name.isupper() else name


def norm_text(text: str) -> str:
    return " ".join(text.lower().split())


def grounded(needle: str | None, text: str) -> bool:
    """True when `needle` appears verbatim (ignoring case and whitespace) in `text`."""
    return bool(needle) and norm_text(needle) in norm_text(text)


def parse_money(raw: str | Decimal | int | float) -> Decimal:
    if isinstance(raw, Decimal):
        return raw.quantize(CENT)
    if isinstance(raw, int | float):
        return Decimal(str(raw)).quantize(CENT)
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", raw)
    if not m:
        raise ValueError(f"no amount in {raw!r}")
    try:
        return Decimal(m.group(0).replace(",", "")).quantize(CENT)
    except InvalidOperation as exc:
        raise ValueError(f"bad amount {raw!r}") from exc


def detect_currency(*texts: str | None) -> str | None:
    for text in texts:
        if not text:
            continue
        low = text.lower()
        for code, pattern in _CURRENCY_MARKERS:
            if pattern.search(low):
                return code
    return None


_DATE_FORMATS = ("%Y-%m-%d", "%B %d %Y", "%b %d %Y", "%d %B %Y", "%d %b %Y", "%Y/%m/%d")


def parse_date(raw: str | date) -> date:
    """Parse the date formats seen on invoices. Raises ValueError for unknown or ambiguous input."""
    if isinstance(raw, date):
        return raw
    s = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", raw.strip(), flags=re.I)
    s = " ".join(s.replace(",", " ").split())
    s = re.sub(r"\bsept\b", "sep", s, flags=re.I)
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    m = re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})", s)
    if m:
        a, b, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if a > 12 >= b:
            return date(year, b, a)
        if b > 12 >= a:
            return date(year, a, b)
        if a == b:
            return date(year, a, b)
        raise ValueError(f"ambiguous date {raw!r} (day/month order unknown)")
    raise ValueError(f"unrecognised date {raw!r}")


def money_str(value: Decimal) -> str:
    return str(value.quantize(CENT))


def _canon(field: str, value: Any) -> Any:
    if value in (None, ""):
        return None
    if field == "amount":
        return parse_money(value)
    if field in ("invoice_date", "due_date"):
        return parse_date(value).isoformat()
    if field == "vendor":
        return norm_vendor(str(value))
    if field in ("currency", "invoice_number"):
        return str(value).strip().upper()
    return value


INVOICE_FIELDS = ("vendor", "invoice_number", "amount", "currency", "invoice_date", "due_date")


def invoice_diff(expected: dict[str, Any], actual: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Fields whose normalised values differ: {field: (expected, actual)}."""
    out = {}
    for f in INVOICE_FIELDS:
        if f in expected and _canon(f, expected.get(f)) != _canon(f, actual.get(f)):
            out[f] = (expected.get(f), actual.get(f))
    return out
