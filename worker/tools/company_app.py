"""Tools for the company application's HTTP API.

Write tools are idempotent by construction:
  1. look for an existing record first (vendor + invoice number), and skip the write if it is there;
  2. send an Idempotency-Key derived from the content, so a repeated POST replays instead of duplicating;
  3. when a write's outcome is unknown (timeout, 5xx), read back before reporting failure;
  4. right before a request leaves, report the record as it was (`ctx.sending`); when the outcome was
     lost (a crash, or a read-back that failed too), `reconcile` reads the app and credits the write to
     this task only if its change is there and nothing else about the record changed.
HTTP failures become typed ToolErrors with a `retryable` flag; nothing here raises on a bad response.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from worker.domain import INVOICE_FIELDS, invoice_diff, norm_invoice_number, norm_vendor, parse_money
from worker.schemas import Invoice, Option, ToolError, ToolResult
from worker.tools.base import USER_ONLY, Tool, ToolContext

UPDATABLE = {"status", "due_date", "amount", "currency", "invoice_date"}


def _detail(r: httpx.Response) -> str:
    try:
        detail = r.json().get("detail", r.text)
    except ValueError:
        detail = r.text
    return json.dumps(detail) if isinstance(detail, dict | list) else str(detail)[:300]


def request(ctx: ToolContext, method: str, path: str, **kw) -> tuple[httpx.Response | None, ToolError | None]:
    try:
        r = ctx.http.request(method, path, **kw)
    except httpx.ConnectTimeout:  # never sent: Windows retries a closed port for ~2 s instead of refusing it
        return None, ToolError(type="connection", message="cannot reach the company app: connect timed out",
                               retryable=True)
    except httpx.TimeoutException:
        return None, ToolError(type="timeout", message=f"{method} {path} timed out", retryable=True)
    except httpx.TransportError as exc:
        return None, ToolError(type="connection", message=f"cannot reach the company app: {exc}", retryable=True)
    code = r.status_code
    if code < 400:
        return r, None
    if code == 429:
        return r, ToolError(type="rate_limited", message=_detail(r), retryable=True)
    if code >= 500:
        return r, ToolError(type="http_5xx", message=f"{code}: {_detail(r)}", retryable=True)
    if code == 404:
        return r, ToolError(type="not_found", message=_detail(r))
    if code == 409:
        return r, ToolError(type="conflict", message=_detail(r))
    return r, ToolError(type="invalid_input", message=f"{code}: {_detail(r)}")


def same_invoice(record: dict, vendor: str, number: str) -> bool:
    """Same vendor (normalised) and same invoice number (case and a leading '#' ignored)."""
    return (norm_vendor(record["vendor"]) == norm_vendor(vendor)
            and norm_invoice_number(record["invoice_number"]) == norm_invoice_number(number))


def find_exact(ctx: ToolContext, vendor: str, number: str) -> tuple[dict | None, ToolError | None]:
    r, err = request(ctx, "GET", "/api/invoices", params={"vendor": vendor})
    if err:
        return None, err
    hits = [i for i in r.json()["invoices"] if same_invoice(i, vendor, number)]
    return (hits[0] if hits else None), None


def idempotency_key(invoice: dict[str, Any]) -> str:
    canonical = {k: invoice.get(k) for k in sorted(invoice)}
    canonical["vendor"] = norm_vendor(invoice["vendor"])
    digest = hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()
    return f"inv-{digest[:32]}"


def _same(field: str, a: Any, b: Any) -> bool:
    if field == "amount" and a is not None and b is not None:
        return parse_money(a) == parse_money(b)
    return (None if a in (None, "") else str(a)) == (None if b in (None, "") else str(b))


def patch_with_readback(ctx: ToolContext, record_id: int, changes: dict[str, Any]) -> ToolResult:
    """Apply `changes`, skipping the call when they are already in place. Shared by update paths."""
    r, err = request(ctx, "GET", f"/api/invoices/{record_id}")
    if err:
        return ToolResult(status="error", error=err)
    current = r.json()
    todo = {k: v for k, v in changes.items() if not _same(k, v, current.get(k))}
    if not todo:
        outcome = "no change needed (already applied)"
        return ToolResult.ok({"id": record_id, "record": current, "outcome": outcome},
                             {"record_id": record_id, "write_outcome": outcome})
    ctx.sending(current)
    r, err = request(ctx, "PATCH", f"/api/invoices/{record_id}", json=todo)
    if err and err.retryable:  # outcome unknown: read back before reporting anything
        r2, err2 = request(ctx, "GET", f"/api/invoices/{record_id}")
        if err2 is None and all(_same(k, v, r2.json().get(k)) for k, v in todo.items()):
            outcome = f"updated (confirmed by read-back after {err.type})"
            ctx.emit("read_back", record_id=record_id, after=err.type, confirmed=True)
            return ToolResult.ok({"id": record_id, "record": r2.json(), "outcome": outcome},
                                 {"record_id": record_id, "write_outcome": outcome})
    if err:
        return ToolResult(status="error", error=err)
    return ToolResult.ok({"id": record_id, "record": r.json(), "outcome": "updated"},
                         {"record_id": record_id, "write_outcome": "updated", "changes": todo})


def reconcile_patch(ctx: ToolContext, record_id: int, changes: dict[str, Any],
                    before: dict[str, Any]) -> ToolResult | None:
    """Did a PATCH sent when the record looked like `before` land? Yes only if every change is in place
    now, was not before, and every other field is as it was."""
    r, err = request(ctx, "GET", f"/api/invoices/{record_id}")
    if err and err.type == "not_found":
        return None  # the record is gone: the normal path reports it
    if err:
        return ToolResult(status="error", error=err)
    current = r.json()
    sent = {k: v for k, v in changes.items() if not _same(k, v, before.get(k))}
    others = [f for f in (*INVOICE_FIELDS, "status") if f not in changes]
    if not sent or not all(_same(k, v, current.get(k)) for k, v in changes.items()) or not all(
            _same(f, before.get(f), current.get(f)) for f in others):
        return None
    outcome = "updated by an earlier attempt (confirmed by read-back)"
    ctx.emit("read_back", record_id=record_id, after="lost outcome", confirmed=True)
    return ToolResult.ok({"id": record_id, "record": current, "outcome": outcome},
                         {"record_id": record_id, "write_outcome": outcome, "changes": sent})


class AppSearch(Tool):
    name = "app_search"
    description = "Search invoices stored in the company application. pick='latest' returns the newest match."
    outputs = {"invoices": "matching records", "id": "record id (pick=latest)", "record": "the record (pick=latest)"}
    refresh_before_write = True

    class Args(BaseModel):
        model_config = ConfigDict(extra="forbid")
        vendor: str | None = Field(None, description="vendor name or part of it")
        invoice_number: str | None = None
        status: Literal["unpaid", "paid", "void"] | None = None
        pick: Literal["all", "latest"] = "all"
        exact: bool = Field(False, description="match the vendor name exactly")

    def run(self, args: Args, ctx: ToolContext) -> ToolResult:
        number = norm_invoice_number(args.invoice_number) if args.invoice_number else None
        params = {k: v for k, v in {"vendor": args.vendor, "invoice_number": number,
                                     "status": args.status}.items() if v}
        r, err = request(ctx, "GET", "/api/invoices", params=params)
        if err:
            return ToolResult(status="error", error=err)
        records = r.json()["invoices"]
        if args.exact and args.vendor:
            records = [i for i in records if norm_vendor(i["vendor"]) == norm_vendor(args.vendor)]
        if args.pick == "all":
            return ToolResult.ok({"invoices": records, "count": len(records)})
        if not records:
            return ToolResult.fail("not_found", f"no invoices in the company app match {params}")
        vendors = sorted({norm_vendor(i["vendor"]): i["vendor"] for i in records}.values())
        if len(vendors) > 1:
            return ToolResult.ask(f"{args.vendor!r} matches more than one vendor in the system. Which one?",
                                  [Option(label=v, args={"vendor": v, "exact": True}) for v in vendors])
        rec = records[0]  # the app sorts by invoice_date desc, id desc
        return ToolResult.ok({"id": rec["id"], "record": rec, "invoices": records}, {"target_record": rec})


class AppGet(Tool):
    name = "app_get"
    description = "Read one invoice record from the company application by id."
    outputs = {"record": "the stored record"}
    refresh_before_write = True

    class Args(BaseModel):
        model_config = ConfigDict(extra="forbid")
        id: int

    def run(self, args: Args, ctx: ToolContext) -> ToolResult:
        r, err = request(ctx, "GET", f"/api/invoices/{args.id}")
        if err:
            return ToolResult(status="error", error=err)
        return ToolResult.ok({"record": r.json()})


class AppCreate(Tool):
    name = "app_create"
    description = ("Enter an invoice into the company application. Skips the write if the same invoice "
                   "is already there; asks before touching a conflicting record.")
    outputs = {"id": "record id", "record": "stored record as returned by the app", "outcome": "what happened"}
    side_effect = "write"

    class Args(BaseModel):
        model_config = ConfigDict(extra="forbid")
        invoice: dict[str, Any] = Field(description="invoice fields from extract_fields")
        on_conflict: Literal["ask", "update"] = Field("ask", json_schema_extra=USER_ONLY)

    def run(self, args: Args, ctx: ToolContext) -> ToolResult:
        try:
            payload = Invoice.model_validate(args.invoice).model_dump(mode="json")
        except ValidationError as exc:
            return ToolResult.fail("invalid_input", f"invoice data invalid: {exc.errors()[:3]}")

        existing, err = find_exact(ctx, payload["vendor"], payload["invoice_number"])
        if err:
            return ToolResult(status="error", error=err)
        if existing:
            diff = invoice_diff(payload, existing)
            if not diff:
                outcome = "already present (no write needed)"
                return ToolResult.ok({"id": existing["id"], "record": existing, "outcome": outcome},
                                     {"record_id": existing["id"], "write_outcome": outcome})
            if args.on_conflict == "update":
                return patch_with_readback(ctx, existing["id"], {k: payload[k] for k in diff})
            lines = "\n".join(f"- {k}: on file {act!r}, invoice says {exp!r}" for k, (exp, act) in diff.items())
            return ToolResult.ask(
                f"Record #{existing['id']} for {payload['vendor']} {payload['invoice_number']} already exists "
                f"with different values:\n{lines}",
                [Option(label=f"Overwrite record #{existing['id']} with the invoice values",
                        args={"on_conflict": "update"})])

        ctx.sending(None)
        r, err = request(ctx, "POST", "/api/invoices", json=payload,
                         headers={"Idempotency-Key": idempotency_key(payload)})
        if err is None:
            outcome = "created" if r.status_code == 201 else "already created by an earlier attempt (replayed)"
            rec = r.json()
        elif err.retryable:
            found, _ = find_exact(ctx, payload["vendor"], payload["invoice_number"])
            if not (found and not invoice_diff(payload, found)):
                ctx.emit("read_back", invoice=payload["invoice_number"], after=err.type, confirmed=False)
                return ToolResult(status="error", error=err)  # not written; retrying is safe (same key)
            ctx.emit("read_back", invoice=payload["invoice_number"], after=err.type, confirmed=True)
            outcome, rec = f"created (confirmed by read-back after {err.type})", found
        else:
            return ToolResult(status="error", error=err)
        return ToolResult.ok({"id": rec["id"], "record": rec, "outcome": outcome},
                             {"record_id": rec["id"], "write_outcome": outcome})

    def reconcile(self, args: Args, before: dict[str, Any] | None, ctx: ToolContext) -> ToolResult | None:
        payload = Invoice.model_validate(args.invoice).model_dump(mode="json")
        if before is not None:  # it was overwriting this record
            return reconcile_patch(ctx, before["id"], {k: payload[k] for k in invoice_diff(payload, before)}, before)
        found, err = find_exact(ctx, payload["vendor"], payload["invoice_number"])
        if err:
            return ToolResult(status="error", error=err)
        if found is None or invoice_diff(payload, found):
            return None  # not created (or someone else's record is there): the normal path handles it
        outcome = "created by an earlier attempt (confirmed by read-back)"
        ctx.emit("read_back", invoice=payload["invoice_number"], after="lost outcome", confirmed=True)
        return ToolResult.ok({"id": found["id"], "record": found, "outcome": outcome},
                             {"record_id": found["id"], "write_outcome": outcome})


class AppUpdate(Tool):
    name = "app_update"
    description = "Change fields of an existing invoice record, e.g. {\"status\": \"paid\"}."
    outputs = {"id": "record id", "record": "updated record", "outcome": "what happened"}
    side_effect = "write"

    class Args(BaseModel):
        model_config = ConfigDict(extra="forbid")
        id: int = Field(description="record id, e.g. from app_search")
        changes: dict[str, Any] = Field(description=f"fields to change; allowed: {sorted(UPDATABLE)}")

    def run(self, args: Args, ctx: ToolContext) -> ToolResult:
        bad = set(args.changes) - UPDATABLE
        if bad or not args.changes:
            return ToolResult.fail("invalid_input", f"cannot change {sorted(bad) or 'nothing'}; "
                                                    f"allowed: {sorted(UPDATABLE)}")
        return patch_with_readback(ctx, args.id, args.changes)

    def reconcile(self, args: Args, before: dict[str, Any] | None, ctx: ToolContext) -> ToolResult | None:
        return reconcile_patch(ctx, args.id, args.changes, before or {})
