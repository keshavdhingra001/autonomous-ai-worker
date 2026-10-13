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

# Active ISO 4217 codes, without fund codes, precious metals and testing codes.
ISO_CURRENCIES = frozenset("""
AED AFN ALL AMD ANG AOA ARS AUD AWG AZN BAM BBD BDT BGN BHD BIF BMD BND BOB BRL BSD BTN BWP BYN BZD
CAD CDF CHF CLP CNY COP CRC CUP CVE CZK DJF DKK DOP DZD EGP ERN ETB EUR FJD FKP GBP GEL GHS GIP GMD
GNF GTQ GYD HKD HNL HTG HUF IDR ILS INR IQD IRR ISK JMD JOD JPY KES KGS KHR KMF KPW KRW KWD KYD KZT
LAK LBP LKR LRD LSL LYD MAD MDL MGA MKD MMK MNT MOP MRU MUR MVR MWK MXN MYR MZN NAD NGN NIO NOK NPR
NZD OMR PAB PEN PGK PHP PKR PLN PYG QAR RON RSD RUB RWF SAR SBD SCR SDG SEK SGD SHP SLE SOS SRD SSP
STN SVC SYP SZL THB TJS TMT TND TOP TRY TTD TWD TZS UAH UGX USD UYU UZS VED VES VND VUV WST XAF XCD
XCG XOF XPF YER ZAR ZMW ZWG
""".split())  # noqa: SIM905 (a block of codes reads better than a list literal)

_DOLLAR = ("USD", "CAD", "AUD", "NZD", "SGD", "HKD", "TWD", "MXN", "ARS", "CLP", "COP")
_RUPEE = ("INR", "PKR", "LKR", "NPR", "MUR")
# (pattern, currencies it can mean), most specific first: each match is blanked before the next pattern
# runs, so "US$" is never also read as "$" and "US dollars" never as "dollars".
_CURRENCY_MARKERS = [(re.compile(p, re.I), codes) for p, codes in [
    (r"\bus\s+dollars?\b", ("USD",)), (r"\bcanadian\s+dollars?\b", ("CAD",)),
    (r"\baustralian\s+dollars?\b", ("AUD",)), (r"\bindian\s+rupees?\b", ("INR",)),
    (r"\bswiss\s+francs?\b", ("CHF",)), (r"\b(?:british\s+pounds?|pounds?\s+sterling|sterling)\b", ("GBP",)),
    (r"\beuros?\b", ("EUR",)), (r"\byen\b", ("JPY",)), (r"\b(?:yuan|renminbi)\b", ("CNY",)),
    (r"\bdollars?\b", _DOLLAR), (r"\brupees?\b", _RUPEE),
    (r"(?<![a-z])us\$", ("USD",)), (r"(?<![a-z])(?:au|a)\$", ("AUD",)), (r"(?<![a-z])(?:ca|c)\$", ("CAD",)),
    (r"(?<![a-z])nz\$", ("NZD",)), (r"(?<![a-z])(?:sg|s)\$", ("SGD",)), (r"(?<![a-z])hk\$", ("HKD",)),
    (r"(?<![a-z])nt\$", ("TWD",)), (r"(?<![a-z])r\$", ("BRL",)), (r"(?<![a-z])mx\$", ("MXN",)),
    *[(re.escape(sym), (code,)) for sym, code in {
        "€": "EUR", "£": "GBP", "₹": "INR", "₩": "KRW", "₽": "RUB", "₺": "TRY", "₫": "VND", "₱": "PHP",
        "₪": "ILS", "฿": "THB", "₦": "NGN", "₴": "UAH", "₸": "KZT", "₼": "AZN", "₾": "GEL", "₵": "GHS",
        "₡": "CRC", "₲": "PYG", "₭": "LAK", "₮": "MNT", "円": "JPY", "zł": "PLN", "Kč": "CZK"}.items()],
    (r"\$", _DOLLAR), (r"¥|￥", ("JPY", "CNY")), (r"\bkr\b", ("SEK", "NOK", "DKK", "ISK")), (r"\brs\b", _RUPEE),
]]
_ISO_TOKEN = re.compile(r"(?<![A-Za-z])[A-Z]{3}(?![A-Za-z])")  # codes count only in capitals: "all" is not ALL
def norm_vendor(name: str) -> str:
    """Comparison key for vendor names: case, punctuation and spacing are ignored."""
    return " ".join(re.sub(r"[^0-9a-z]+", " ", name.lower()).split())


def norm_invoice_number(number: str) -> str:
    """Invoice numbers as entered and compared: "#gx-2210" and "GX-2210" are the same number."""
    return number.strip().lstrip("#").strip().upper()


def display_vendor(name: str) -> str:
    name = " ".join(name.split()).strip(" .,:;")
    return name.title() if name.isupper() else name


def norm_text(text: str) -> str:
    return " ".join(text.lower().split())


def grounded(needle: str | None, text: str) -> bool:
    """True when `needle` appears verbatim (ignoring case and whitespace) in `text`."""
    return bool(needle) and norm_text(needle) in norm_text(text)


def parse_money(raw: str | Decimal | int | float, exact: bool = False) -> Decimal:
    """Amount in cents. With `exact`, refuse amounts that rounding to cents would change and number
    formats such as 1.234,56 (instead of reading them as 1.23)."""
    if isinstance(raw, Decimal):
        return raw.quantize(CENT)
    if isinstance(raw, int | float):
        return Decimal(str(raw)).quantize(CENT)
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", raw)
    if not m:
        raise ValueError(f"no amount in {raw!r}")
    try:
        value = Decimal(m.group(0).replace(",", ""))
    except InvalidOperation as exc:
        raise ValueError(f"bad amount {raw!r}") from exc
    if exact and (re.match(r"[.,]\d", raw[m.end():]) or value != value.quantize(CENT)):
        raise ValueError(f"{raw!r} is not a plain amount with at most 2 decimal places "
                         "(other number formats are not converted)")
    return value.quantize(CENT)


def currency_markers(text: str) -> list[tuple[str, ...]]:
    """Each currency code, symbol or name in `text`, as the currencies it can mean."""
    found = []
    for pattern, codes in _CURRENCY_MARKERS:
        found += [codes] * len(pattern.findall(text))
        text = pattern.sub(" ", text)
    return found + [(code,) for code in _ISO_TOKEN.findall(text) if code in ISO_CURRENCIES]


def currency_codes(text: str) -> set[str]:
    return {code for codes in currency_markers(text) for code in codes}


def read_currency(texts: list[str | None], default: str) -> tuple[str | None, list[str]]:
    """The currency `texts` state: (code, candidates).

    `candidates` are the currencies the texts could mean (empty when they name none). `code` is set
    when exactly one fits, or when a shared symbol such as "$" fits the default currency; otherwise
    it is None and a person has to choose.
    """
    markers = [codes for text in texts if text for codes in currency_markers(text)]
    if not markers:
        return None, []
    common = set(markers[0]).intersection(*markers[1:])
    if len(common) == 1:
        return next(iter(common)), sorted(common)
    if common:
        return (default if default in common else None), sorted(common)
    definite = {codes[0] for codes in markers if len(codes) == 1}  # the texts contradict each other
    return None, sorted(definite or {c for codes in markers for c in codes})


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
    if field == "invoice_number":
        return norm_invoice_number(str(value))
    if field == "currency":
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
