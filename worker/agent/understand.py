"""Turning a request into a TaskSpec.

A model reads the request when one is available; the rule-based reader covers the phrasings the
supported tasks use and is the fallback. Either way the result is checked here: a vendor or invoice
number the model reports must literally appear in the request, and which parameters are still
missing is always computed from the intent's requirements, never taken from a model.

Which task it is, is decided in code from what the request plainly states (`read_intent`). A
negated request ("don't mark it paid") or one asking for something the worker never does (delete,
void, refund, pay, unmark, change) is refused. A request that names an invoice but states no task,
or states two, is asked about. A model's reading of the task is used only when it is the one task the
request states; otherwise the user is asked.
"""

from __future__ import annotations

import re

from worker.agent.intents import INTENTS, INVOICE_NAMED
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
_NEGATED = re.compile(r"\b(?:not|never|cannot|no\s+longer|\w+n't|dont|doesnt|didnt|shouldnt|mustnt|wont|cant)\b",
                      re.I)
_UNMARK = re.compile(r"\b(?:mark|set|flag|make|record|change)\w*\b.*\bunpaid\b", re.I | re.S)
_NEVER_DONE = re.compile(r"\b(?:delet|remov|void|cancel|refund|revers|undo|revert|unmark|amend|modif|edit|updat|"
                         r"chang)\w*\b|\b(?:pay|pays|paying|payments?)\b", re.I)

QUESTIONS = {
    "vendor": "Which vendor is the invoice from?",
    "invoice_number": "Which invoice number?",
}


def read_intent(request: str, proposed: str | None = None) -> tuple[str, list[str], str]:
    """(intent, tasks to ask the user about, why it is refused) from what the request states.

    `proposed` is a model's reading; it is used only when it is the one task the request states.
    """
    text = request.replace("\u2019", "'")
    if m := _NEGATED.search(text):
        return "unsupported", [], f"it says {m.group(0)!r}, and I only carry out a plainly stated task"
    if _UNMARK.search(text):
        return "unsupported", [], "marking an invoice unpaid is not something I do"
    if m := _NEVER_DONE.search(text):
        return "unsupported", [], (f"{m.group(0)!r} is not something I do: I enter invoices and mark them paid, "
                                   "and never delete, void, refund, pay or change them")
    stated = [name for name, d in INTENTS.items() if all(p.search(text) for p in d.stated)]
    if len(stated) == 1 and proposed in (None, stated[0]):
        return stated[0], [], ""
    if not stated and not INVOICE_NAMED.search(text):
        return "unsupported", [], ""
    ask = [p for p in (proposed,) if p in INTENTS and p not in stated] + stated
    return "unsupported", ask or list(INTENTS), ""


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
    intent, candidates, refusal = read_intent(request)
    m = _INVOICE_NUMBER.search(request)
    spec = TaskSpec(raw_request=request, intent=intent, vendor=rules_vendor(request),
                    invoice_number=m.group(0) if m else None, source="rules", candidates=candidates,
                    refusal=refusal)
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
    intent, candidates, refusal = read_intent(request, reply.intent)
    if reply.intent in INTENTS and intent != reply.intent:
        notes.append(f"the model read the request as {reply.intent}, which the request does not plainly state; "
                     + ("refused" if refusal else "asked which task" if candidates else "not a supported task"))
    spec = TaskSpec(raw_request=request, intent=intent, source="llm", candidates=candidates, refusal=refusal,
                    **values)
    spec.missing = missing_params(spec)
    return spec
