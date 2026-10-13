"""Turning a request into a TaskSpec.

A model reads the request when one is available; the rule-based reader covers the phrasings the
supported tasks use and is the fallback. Either way the result is checked here: a vendor or invoice
number the model reports must literally appear in the request, and which parameters are still
missing is always computed from the intent's requirements, never taken from a model.
"""

from __future__ import annotations

import re

from worker.agent.intents import INTENTS
from worker.domain import grounded, norm_invoice_number
from worker.llm.client import LLMUnavailable
from worker.llm.prompts import UnderstandReply, understand_prompt
from worker.schemas import TaskSpec

_WORD = r"[A-Z][\w&'.-]*"
_NAME = rf"({_WORD}(?:\s+{_WORD})*)"
_VENDOR_PATTERNS = [
    re.compile(rf"(?i:\bfrom)\s+{_NAME}"),
    re.compile(rf"(?i:\b(?:latest|last|newest|most\s+recent))\s+{_NAME}\s+(?i:invoice)"),
    re.compile(rf"(?i:\bfor)\s+{_NAME}"),
]
_INVOICE_NUMBER = re.compile(r"\b[A-Z]{1,4}-\d{2,6}\b")
_MARK_PAID = re.compile(r"\b(mark|set)\b.*\bpaid\b", re.I)

QUESTIONS = {
    "vendor": "Which vendor is the invoice from?",
    "invoice_number": "Which invoice number?",
}


def rules_intent(request: str) -> str:
    if _MARK_PAID.search(request):
        return "mark_invoice_paid"
    if "invoice" in request.lower():
        return "process_invoice"
    return "unsupported"


def rules_vendor(request: str) -> str | None:
    for pattern in _VENDOR_PATTERNS:
        m = pattern.search(request)
        if m:
            name = m.group(1).rstrip(".,;:!?'\"")
            if name and not _INVOICE_NUMBER.fullmatch(name):
                return name
    return None


def missing_params(spec: TaskSpec) -> list[str]:
    intent = INTENTS.get(spec.intent)
    if intent is None:
        return []
    return [p for p in intent.required_params if not getattr(spec, p)]


def rules_understand(request: str) -> TaskSpec:
    intent = rules_intent(request)
    if intent not in INTENTS:
        intent = "unsupported"
    m = _INVOICE_NUMBER.search(request)
    spec = TaskSpec(raw_request=request, intent=intent, vendor=rules_vendor(request),
                    invoice_number=m.group(0) if m else None, source="rules")
    spec.missing = missing_params(spec)
    return spec


def understand(request: str, session=None, notes: list[str] | None = None) -> TaskSpec:
    notes = notes if notes is not None else []
    if session is None or not session.available("understand"):
        return rules_understand(request)
    system, user = understand_prompt(request, {name: d.description for name, d in INTENTS.items()})
    try:
        reply, _ = session.complete_json("understand", system, user, UnderstandReply)
    except LLMUnavailable as exc:
        notes.append(f"model unavailable for understanding the request ({exc}); used the rule-based reader")
        return rules_understand(request)

    values = {}
    for name in ("vendor", "invoice_number"):
        value = getattr(reply, name)
        value = " ".join(value.split()) if value else None
        if value and not grounded(value, request):
            notes.append(f"the model's {name.replace('_', ' ')} {value!r} is not in the request; ignored")
            value = None
        if name == "invoice_number" and value:
            value = norm_invoice_number(value) or None
        values[name] = value
    intent = reply.intent if reply.intent in INTENTS else "unsupported"
    spec = TaskSpec(raw_request=request, intent=intent, source="llm", **values)
    spec.missing = missing_params(spec)
    return spec
