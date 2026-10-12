"""Simulated company application: a small accounts-payable service with a JSON API and an HTML view.

It is deliberately independent of the agent (no imports from `worker`) so it behaves like an
external system. It also supports deterministic fault injection so failure handling can be tested
and demonstrated on demand:

    POST /admin/faults {"op": "create", "mode": "error", "count": 1}
    modes: error (503 before doing anything) | commit_then_500 (save, then report 500)
           slow (sleep `seconds`, then proceed) | drift (store amount minus 1.00, echo the request)
    count: how many requests the fault applies to; -1 means until cleared.
"""

from __future__ import annotations

import html
import re
import threading
import time
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from .db import Database

Op = Literal["create", "list", "get", "update"]


def norm_vendor(name: str) -> str:
    return " ".join(re.sub(r"[^0-9a-z]+", " ", name.lower()).split())


class InvoiceIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    vendor: str = Field(min_length=1, max_length=200)
    invoice_number: str = Field(min_length=1, max_length=64)
    amount: Decimal = Field(gt=0, max_digits=14, decimal_places=2)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    invoice_date: date
    due_date: date | None = None


class InvoicePatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    amount: Decimal | None = Field(default=None, gt=0, max_digits=14, decimal_places=2)
    currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")
    invoice_date: date | None = None
    due_date: date | None = None
    status: Literal["unpaid", "paid", "void"] | None = None


class FaultIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Op
    mode: Literal["error", "commit_then_500", "slow", "drift"]
    count: int = 1
    seconds: float = Field(default=0.0, ge=0, le=60)


class Faults:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: dict[str, FaultIn] = {}

    def set(self, fault: FaultIn) -> None:
        with self._lock:
            self._active[fault.op] = fault.model_copy()

    def take(self, op: str) -> FaultIn | None:
        """Consume one use of the fault for `op`, if any."""
        with self._lock:
            fault = self._active.get(op)
            if fault is None or fault.count == 0:
                return None
            if fault.count > 0:
                fault.count -= 1
            return fault.model_copy()

    def clear(self) -> None:
        with self._lock:
            self._active.clear()

    def snapshot(self) -> list[dict]:
        with self._lock:
            return [f.model_dump() for f in self._active.values()]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _to_cents(amount: Decimal) -> int:
    return int((amount * 100).to_integral_value())


def _out(row) -> dict:
    return {
        "id": row["id"],
        "vendor": row["vendor"],
        "invoice_number": row["invoice_number"],
        "amount": str((Decimal(row["amount_cents"]) / 100).quantize(Decimal("0.01"))),
        "currency": row["currency"],
        "invoice_date": row["invoice_date"],
        "due_date": row["due_date"],
        "status": row["status"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def create_app(db_path: Path) -> FastAPI:
    db = Database(db_path)
    faults = Faults()
    app = FastAPI(title="Centralign Demo Co. — Accounts Payable (simulated)")
    app.state.db = db
    app.state.faults = faults

    def before(op: str) -> FaultIn | None:
        fault = faults.take(op)
        if fault and fault.mode == "error":
            raise HTTPException(503, f"injected fault: {op} unavailable")
        if fault and fault.mode == "slow":
            time.sleep(fault.seconds)
        return fault

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/api/invoices")
    def list_invoices(
        vendor: str | None = None, invoice_number: str | None = None, status: str | None = None
    ) -> dict:
        before("list")
        sql, params = "SELECT * FROM invoices WHERE 1=1", []
        if vendor:
            sql += " AND vendor_norm LIKE ?"
            params.append(f"%{norm_vendor(vendor)}%")
        if invoice_number:
            sql += " AND invoice_number = ?"
            params.append(invoice_number.strip())
        if status:
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY invoice_date DESC, id DESC"
        with db.connect() as conn:
            return {"invoices": [_out(r) for r in conn.execute(sql, params)]}

    @app.get("/api/invoices/{invoice_id}")
    def get_invoice(invoice_id: int) -> dict:
        before("get")
        with db.connect() as conn:
            row = conn.execute("SELECT * FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
        if row is None:
            raise HTTPException(404, f"invoice {invoice_id} not found")
        return _out(row)

    @app.post("/api/invoices", status_code=201)
    def create_invoice(
        inv: InvoiceIn, response: Response, idempotency_key: str | None = Header(default=None)
    ) -> dict:
        fault = before("create")
        vnorm = norm_vendor(inv.vendor)
        with db.connect() as conn:
            if idempotency_key:
                row = conn.execute(
                    "SELECT * FROM invoices WHERE idempotency_key = ?", (idempotency_key,)
                ).fetchone()
                if row is not None:  # same request seen before: replay the original result
                    response.status_code = 200
                    return _out(row)
            existing = conn.execute(
                "SELECT id FROM invoices WHERE vendor_norm = ? AND invoice_number = ?",
                (vnorm, inv.invoice_number.strip()),
            ).fetchone()
            if existing is not None:
                raise HTTPException(
                    409, {"message": "invoice already exists", "existing_id": existing["id"]}
                )
            cents = _to_cents(inv.amount)
            stored = cents - 100 if fault and fault.mode == "drift" else cents
            now = _now()
            cur = conn.execute(
                "INSERT INTO invoices (vendor, vendor_norm, invoice_number, amount_cents, currency,"
                " invoice_date, due_date, idempotency_key, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    inv.vendor.strip(),
                    vnorm,
                    inv.invoice_number.strip(),
                    stored,
                    inv.currency,
                    inv.invoice_date.isoformat(),
                    inv.due_date.isoformat() if inv.due_date else None,
                    idempotency_key,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM invoices WHERE id = ?", (cur.lastrowid,)).fetchone()
        if fault and fault.mode == "commit_then_500":
            raise HTTPException(500, "injected fault: failed after commit")
        out = _out(row)
        if fault and fault.mode == "drift":
            out["amount"] = str(inv.amount)  # a buggy system that echoes the request, not what it stored
        return out

    @app.patch("/api/invoices/{invoice_id}")
    def update_invoice(invoice_id: int, patch: InvoicePatch) -> dict:
        fault = before("update")
        changes = patch.model_dump(exclude_unset=True)
        cols = {}
        for key, value in changes.items():
            if key == "amount":
                cols["amount_cents"] = _to_cents(value)
            elif isinstance(value, date):
                cols[key] = value.isoformat()
            else:
                cols[key] = value
        with db.connect() as conn:
            if conn.execute("SELECT 1 FROM invoices WHERE id = ?", (invoice_id,)).fetchone() is None:
                raise HTTPException(404, f"invoice {invoice_id} not found")
            if cols:
                cols["updated_at"] = _now()
                assignments = ", ".join(f"{c} = ?" for c in cols)
                conn.execute(
                    f"UPDATE invoices SET {assignments} WHERE id = ?", [*cols.values(), invoice_id]
                )
            row = conn.execute("SELECT * FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
        if fault and fault.mode == "commit_then_500":
            raise HTTPException(500, "injected fault: failed after commit")
        return _out(row)

    @app.post("/admin/faults")
    def set_fault(fault: FaultIn) -> dict:
        faults.set(fault)
        return {"active": faults.snapshot()}

    @app.get("/admin/faults")
    def get_faults() -> dict:
        return {"active": faults.snapshot()}

    @app.delete("/admin/faults")
    def clear_faults() -> dict:
        faults.clear()
        return {"active": []}

    @app.post("/admin/reset")
    def reset() -> dict:
        db.reset()
        faults.clear()
        return {"status": "reset"}

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        with db.connect() as conn:
            rows = [_out(r) for r in conn.execute("SELECT * FROM invoices ORDER BY id DESC")]
        cells = "".join(
            "<tr>"
            + "".join(
                f"<td>{html.escape(str(r[k] if r[k] is not None else '—'))}</td>"
                for k in ("id", "vendor", "invoice_number", "amount", "currency", "invoice_date",
                          "due_date", "status", "updated_at")
            )
            + "</tr>"
            for r in rows
        ) or '<tr><td colspan="9" class="empty">No invoices yet</td></tr>'
        return f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="3"><title>Accounts Payable</title>
<style>
 body {{ font: 15px/1.4 system-ui, sans-serif; margin: 24px; color: #1d2433; background: #f6f7f9; }}
 h1 {{ font-size: 20px; margin: 0 0 4px; }} p {{ margin: 0 0 16px; color: #5b6475; }}
 .wrap {{ overflow-x: auto; }}
 table {{ border-collapse: collapse; width: 100%; background: #fff; }}
 th, td {{ padding: 8px 10px; border-bottom: 1px solid #e3e6eb; text-align: left; white-space: nowrap; }}
 th {{ background: #eef1f5; font-weight: 600; }} td.empty {{ color: #8a93a3; text-align: center; }}
</style></head><body>
<h1>Centralign Demo Co. — Accounts Payable</h1>
<p>Simulated internal system · {len(rows)} invoice(s) · refreshes every 3 s</p>
<div class="wrap"><table><thead><tr><th>ID</th><th>Vendor</th><th>Invoice #</th><th>Amount</th>
<th>Currency</th><th>Invoice date</th><th>Due date</th><th>Status</th><th>Updated</th></tr></thead>
<tbody>{cells}</tbody></table></div></body></html>"""

    return app
