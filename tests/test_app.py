"""The simulated company app: storage guarantees and deterministic fault injection."""

import time

import httpx

from tests.conftest import ACME_1057


def test_create_get_and_list(app_server):
    r = app_server.create(**ACME_1057)
    assert r.status_code == 201
    rec = r.json()
    assert rec["amount"] == "4250.00" and rec["status"] == "unpaid"
    got = httpx.get(f"{app_server.url}/api/invoices/{rec['id']}").json()
    assert got == rec
    assert [i["id"] for i in app_server.invoices(vendor="acme")] == [rec["id"]]
    assert app_server.invoices(vendor="globex") == []


def test_idempotency_key_replays_instead_of_duplicating(app_server):
    headers = {"Idempotency-Key": "k-1"}
    first = httpx.post(f"{app_server.url}/api/invoices", json=ACME_1057, headers=headers)
    second = httpx.post(f"{app_server.url}/api/invoices", json=ACME_1057, headers=headers)
    assert (first.status_code, second.status_code) == (201, 200)
    assert first.json()["id"] == second.json()["id"]
    assert len(app_server.invoices()) == 1


def test_same_vendor_and_number_conflicts(app_server):
    app_server.create(**ACME_1057)
    r = app_server.create(**{**ACME_1057, "vendor": "ACME CORP.", "amount": "1.00"})
    assert r.status_code == 409
    assert r.json()["detail"]["existing_id"] == 1


def test_money_is_exact_and_validated(app_server):
    r = app_server.create(**{**ACME_1057, "amount": "19999999.99"})
    assert r.json()["amount"] == "19999999.99"
    assert app_server.create(**{**ACME_1057, "invoice_number": "X-1", "amount": "0"}).status_code == 422
    assert app_server.create(**{**ACME_1057, "invoice_number": "X-2", "amount": "1.005"}).status_code == 422
    assert app_server.create(**{**ACME_1057, "invoice_number": "X-3", "currency": "usd"}).status_code == 422


def test_fault_error_applies_once(app_server):
    app_server.fault("create", "error", count=1)
    assert app_server.create(**ACME_1057).status_code == 503
    assert app_server.create(**ACME_1057).status_code == 201


def test_fault_commit_then_500_still_saves(app_server):
    app_server.fault("create", "commit_then_500")
    assert app_server.create(**ACME_1057).status_code == 500
    assert len(app_server.invoices()) == 1


def test_fault_drift_echoes_request_but_stores_wrong_amount(app_server):
    app_server.fault("create", "drift")
    r = app_server.create(**ACME_1057)
    assert r.status_code == 201 and r.json()["amount"] == "4250.00"
    assert app_server.invoices()[0]["amount"] == "4249.00"


def test_fault_slow_delays(app_server):
    app_server.fault("list", "slow", seconds=0.3)
    t0 = time.monotonic()
    app_server.invoices()
    assert time.monotonic() - t0 >= 0.3


def test_patch_status_and_validation(app_server):
    rec = app_server.create(**ACME_1057).json()
    url = f"{app_server.url}/api/invoices/{rec['id']}"
    assert httpx.patch(url, json={"status": "paid"}).json()["status"] == "paid"
    assert httpx.patch(url, json={"status": "lost"}).status_code == 422
    assert httpx.patch(f"{app_server.url}/api/invoices/999", json={"status": "paid"}).status_code == 404


def test_html_view_lists_invoices(app_server):
    app_server.create(**ACME_1057)
    page = httpx.get(app_server.url + "/").text
    assert "INV-1057" in page and "Acme Corp" in page
