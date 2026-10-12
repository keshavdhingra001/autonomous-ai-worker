from datetime import date
from decimal import Decimal

import pytest

from worker.domain import grounded, invoice_diff, norm_vendor, parse_date, parse_money, read_currency


@pytest.mark.parametrize("raw, expected", [
    ("2026-09-28", date(2026, 9, 28)),
    ("September 15, 2026", date(2026, 9, 15)),
    ("Sep 30, 2026", date(2026, 9, 30)),
    ("Sept 3rd 2026", date(2026, 9, 3)),
    ("30 Oct 2026", date(2026, 10, 30)),
    ("28/09/2026", date(2026, 9, 28)),
    ("09/28/2026", date(2026, 9, 28)),
])
def test_parse_date_formats(raw, expected):
    assert parse_date(raw) == expected


def test_parse_date_rejects_ambiguous_and_garbage():
    with pytest.raises(ValueError, match="ambiguous"):
        parse_date("03/04/2026")
    with pytest.raises(ValueError):
        parse_date("next tuesday")


def test_parse_money():
    assert parse_money("USD 4,250.00") == Decimal("4250.00")
    assert parse_money("$2,980.5") == Decimal("2980.50")
    with pytest.raises(ValueError):
        parse_money("n/a")


def test_parse_money_exact_refuses_rounding_and_other_formats():
    assert parse_money("USD 4,250.00", exact=True) == Decimal("4250.00")
    assert parse_money("425,000", exact=True) == Decimal("425000.00")
    for raw in ("1,234.567", "1.234,56", "1.000,00"):
        with pytest.raises(ValueError):
            parse_money(raw, exact=True)


def test_read_currency():
    assert read_currency(["USD 4,250.00"], "USD") == ("USD", ["USD"])
    assert read_currency(["All amounts in EUR"], "USD") == ("EUR", ["EUR"])  # "All" is not the code ALL
    assert read_currency(["US$ 5.00"], "EUR") == ("USD", ["USD"])
    assert read_currency(["Swiss francs"], "USD") == ("CHF", ["CHF"])
    assert read_currency(["円"], "USD") == ("JPY", ["JPY"])
    code, candidates = read_currency(["$12.00"], "USD")
    assert code == "USD" and "CAD" in candidates
    assert read_currency(["$12.00"], "EUR")[0] is None  # "$" is not the default: someone must choose
    assert read_currency(["¥"], "USD") == (None, ["CNY", "JPY"])
    assert read_currency(["¥", "JPY 4.00"], "USD") == ("JPY", ["JPY"])
    assert read_currency(["USD", "€ 5.00"], "USD") == (None, ["EUR", "USD"])  # contradiction
    assert read_currency(["total for users 12.00", None], "USD") == (None, [])
    assert read_currency(["Eurotech Supplies"], "USD") == (None, [])


def test_vendor_and_grounding_normalisation():
    assert norm_vendor("ACME CORP.") == norm_vendor("Acme  Corp") == "acme corp"
    assert grounded("Total Due:   USD 4,250.00", "...\ntotal due: usd 4,250.00\n")
    assert not grounded("4,520.00", "Total Due: USD 4,250.00")


def test_invoice_diff_normalises_before_comparing():
    a = {"vendor": "ACME CORP", "amount": "4250", "invoice_date": "2026-09-28", "due_date": None}
    b = {"vendor": "Acme Corp", "amount": "4250.00", "invoice_date": "2026-09-28", "due_date": None}
    assert invoice_diff(a, b) == {}
    assert invoice_diff(a, {**b, "amount": "4249.00"}) == {"amount": ("4250", "4249.00")}
