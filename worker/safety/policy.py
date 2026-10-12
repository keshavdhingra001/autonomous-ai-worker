"""When a write needs a human's approval before it runs.

Deterministic and conservative: large amounts, foreign currencies, overwriting existing records,
every update to an existing record, and any write tool this policy does not know.
"""

from __future__ import annotations

import json
from typing import Any

from worker.config import Config
from worker.domain import money_str, parse_money


def approval_reason(tool_name: str, args: dict[str, Any], cfg: Config) -> str | None:
    """Why this write needs approval, or None when it may run unattended."""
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
        return f"it changes record #{args.get('id')}: {json.dumps(args.get('changes'), sort_keys=True)}"
    return "unrecognised write action"
