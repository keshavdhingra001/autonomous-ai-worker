"""When a write needs a human's approval before it runs, and what exactly an approval covers.

Deterministic and conservative: large amounts, foreign currencies, overwriting existing records,
every update to an existing record, and any write tool this policy does not know. An approval covers
one exact write: the tool, its resolved arguments and the record the question showed. Anything
different is asked again.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from worker.config import Config
from worker.domain import money_str, parse_money

SHOWN_FIELDS = ("id", "vendor", "invoice_number", "amount", "currency", "status")


def fingerprint(tool_name: str, args: dict[str, Any], shown: dict[str, Any] | None = None) -> str:
    """Identifies one exact write: tool, resolved arguments and the record shown with the question."""
    blob = json.dumps({"tool": tool_name, "args": args, "shown": shown}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:32]


def approval_reason(tool_name: str, args: dict[str, Any], cfg: Config,
                    record: dict[str, Any] | None = None) -> str | None:
    """Why this write needs approval, or None when it may run unattended.

    `record` is the stored record an update targets, as the task last read it.
    """
    if tool_name == "app_create":
        inv = args.get("invoice") or {}
        reasons = []
        try:
            amount = parse_money(inv.get("amount", ""))
            threshold = cfg.safety.approval_amount_threshold
            if amount >= threshold:
                reasons.append(f"amount {money_str(amount)} is at or above the approval threshold {money_str(threshold)}")
        except ValueError:
            reasons.append(f"amount {inv.get('amount')!r} could not be checked against the threshold")
        currency = str(inv.get("currency") or "").upper()
        if currency != cfg.safety.default_currency:
            reasons.append(f"currency {currency or 'unknown'} is not {cfg.safety.default_currency}")
        if args.get("on_conflict") == "update":
            reasons.append("it overwrites an existing record")
        return "; ".join(reasons) or None
    if tool_name == "app_update":
        changes = args.get("changes") or {}
        exact = json.dumps(changes, sort_keys=True)
        if not record:
            return f"it changes record #{args.get('id')}: {exact}"
        what = ", ".join(f"{k} {record.get(k)} → {v}" for k, v in changes.items())
        return (f"it changes record #{args.get('id')} (vendor {record.get('vendor')}, invoice "
                f"{record.get('invoice_number')}, amount {record.get('amount')} {record.get('currency')}, "
                f"current status {record.get('status')}): {what}; exact change {exact}")
    return "unrecognised write action"
