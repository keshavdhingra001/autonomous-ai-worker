"""The tasks the worker supports.

An intent is everything task-specific in one place: which parameters the request must supply, the
phrasings that state the task, which tools a valid plan must use, which writes the task may make and
where their values must come from, a template plan (also the fallback when no model can plan), how to
verify the outcome, and how to describe it. The executor itself knows nothing about invoices, so a
new task type is a new entry here plus its verifier.

A write's rule is checked twice: on the plan, as references between steps (the invoice to enter is the
output of an extract_fields step that read a document find_documents found), and again on the values
right before the write runs, against what the steps of this task actually returned. A value is never
trusted because it fits the tool's schema.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from worker.agent.planner import RefError, ref_target, resolve_refs
from worker.agent.verifier import verify_invoice_entry, verify_mark_paid
from worker.config import Config
from worker.domain import grounded, norm_invoice_number, norm_vendor
from worker.safety.policy import SHOWN_FIELDS
from worker.schemas import Step, TaskSpec, TaskState, Verification
from worker.tools.extract import Extraction, finalize
from worker.tools.files import scan_documents

WriteCheck = tuple[str | None, dict[str, Any] | None]  # (why the write is refused, or None; the record it targets)

# The request names an invoice: the word, or an invoice number such as INV-1057.
INVOICE_NAMED = re.compile(r"(?i:\b(?:invoices?|bills?)\b)|\b[A-Z]{1,4}-\d{2,6}\b")


@dataclass(frozen=True)
class WriteRule:
    """Where a write's values must come from. `plan(step, earlier_steps)` lists what is wrong with the
    step's references in a plan; `run(resolved_args, state, cfg)` checks the values about to be written."""

    plan: Callable[[Step, dict[str, Step]], list[str]]
    run: Callable[[dict[str, Any], TaskState, Config], WriteCheck]


@dataclass(frozen=True)
class IntentDef:
    name: str
    description: str
    stated: tuple[re.Pattern, ...]  # the request states this task when every pattern matches
    required_params: tuple[str, ...]
    required_tools: tuple[str, ...]
    writes: dict[str, WriteRule]  # the only write tools this task may use, and where their values come from
    selects: Callable[[Step, TaskSpec], list[str]]  # a new plan step must select what the request asked for
    template: Callable[[TaskSpec], list[Step]]
    verify: Callable[[TaskState, Config], Verification]
    describe: Callable[[TaskState], str]
    example: TaskSpec  # a request of this kind; with its template plan, the worked example a model plans from


def ref(target: str) -> dict[str, str]:
    return {"$ref": target}


def check_write(intent: IntentDef, state: TaskState, tool_name: str, args: dict[str, Any],
                cfg: Config) -> WriteCheck:
    """Whether this write, with its references resolved, is one the task may make right now."""
    rule = intent.writes.get(tool_name)
    if rule is None:
        return f"a {intent.name} task never writes with {tool_name}", None
    return rule.run(args, state, cfg)


def _from(value: Any, earlier: dict[str, Step], tool: str, outputs: tuple[str, ...]) -> Step | None:
    """The earlier `tool` step that `value` is exactly a reference to (one of `outputs`), else None."""
    target = ref_target(value)
    if target is None:
        return None
    src = earlier.get(target[0])
    return src if src is not None and src.tool == tool and target[1] in outputs else None


def _done(state: TaskState, tool: str) -> list[Step]:
    return [s for s in state.plan.steps if s.tool == tool and s.status == "done" and s.result is not None]


def _requested(spec: TaskSpec | None, vendor: str | None, number: str | None, what: str) -> str | None:
    """Why `what` (a document or record) is not the one the request asked for, or None."""
    if spec is None or not spec.vendor:
        return None
    if norm_vendor(spec.vendor) not in norm_vendor(vendor or ""):
        return f"{what} is from {vendor!r}, not from the requested vendor {spec.vendor!r}"
    if spec.invoice_number and norm_invoice_number(number or "") != norm_invoice_number(spec.invoice_number):
        return f"{what} is invoice {number!r}, not the requested {spec.invoice_number!r}"
    return None


def _selects(tool: str, vendor_arg: str) -> Callable[[Step, TaskSpec], list[str]]:
    """A `tool` step in a new plan searches for the requested vendor, and for the requested invoice
    number or else the latest invoice."""

    def check(step: Step, spec: TaskSpec) -> list[str]:
        if step.tool != tool:
            return []
        errors = []
        vendor = step.args.get(vendor_arg)
        if not isinstance(vendor, str) or norm_vendor(spec.vendor or "") not in norm_vendor(vendor):
            errors.append(f"{tool}.{vendor_arg} must be the requested vendor {spec.vendor!r}")
        number = step.args.get("invoice_number")
        if spec.invoice_number:
            if not (isinstance(number, str)
                    and norm_invoice_number(number) == norm_invoice_number(spec.invoice_number)):
                errors.append(f"{tool}.invoice_number must be the requested {spec.invoice_number!r}")
        elif number is not None:
            errors.append(f"{tool}.invoice_number must not be set: the request asks for the latest invoice")
        return errors

    return check


# --- process_invoice ------------------------------------------------------------------------

def _invoice_lineage(step: Step, earlier: dict[str, Step]) -> list[str]:
    extract = _from(step.args.get("invoice"), earlier, "extract_fields", ("fields",))
    if extract is None:
        return ['app_create.invoice must be {"$ref": "<extract_fields step>.fields"}: an invoice is never '
                "written out in a plan or taken from another step"]
    read = _from(extract.args.get("text"), earlier, "read_document", ("text",))
    if read is None:
        return [f"extract_fields step {extract.id} supplies the invoice, so its text must be "
                '{"$ref": "<read_document step>.text"}']
    if _from(read.args.get("path"), earlier, "find_documents", ("path",)) is None:
        return [f"read_document step {read.id} supplies the invoice text, so its path must be "
                '{"$ref": "<find_documents step>.path"}']
    return []


def _extracted_from_document(extract: Step, invoice: dict[str, Any], state: TaskState, cfg: Config) -> str | None:
    """Why `invoice` is not what `extract` read from a document this task found, or None."""
    try:
        text = resolve_refs(extract.args.get("text"), {s.id: s for s in state.plan.steps})
    except RefError as exc:
        return f"the text extract_fields step {extract.id} read cannot be traced: {exc}"
    found = {s.result.data.get("path"): s.result.data for s in _done(state, "find_documents")}
    doc = next((found[r.result.data["path"]] for r in _done(state, "read_document")
                if r.result.data.get("text") == text and r.result.data.get("path") in found), None)
    if doc is None:
        return f"extract_fields step {extract.id} did not read a document that find_documents found in this task"
    evidence = extract.result.facts.get("evidence") or {}
    loose = sorted(k for k, snippet in evidence.items() if not grounded(snippet, text))
    if loose:
        return f"the extracted {', '.join(loose)} cannot be found in the document"
    fields = finalize(Extraction(**evidence), text, cfg.safety.default_currency, extract.args.get("currency"))[0]
    if not fields or fields != invoice:
        return "the invoice differs from what the document's text yields"
    what = f"document {doc.get('path')}"
    problem = _requested(state.spec, doc.get("vendor"), doc.get("invoice_number"), what)
    if problem or (state.spec and state.spec.invoice_number):
        return problem
    vendor = norm_vendor(doc.get("vendor") or "")
    newer = [d for d in scan_documents(cfg)[0] if d.vendor and norm_vendor(d.vendor) == vendor
             and (d.invoice_date or "") > (doc.get("invoice_date") or "")]
    if newer:
        return (f"{what} is not the latest invoice the request asks for: "
                + ", ".join(f"{d.invoice_number} ({d.invoice_date})" for d in newer) + " is newer")
    return None


def _invoice_provenance(args: dict[str, Any], state: TaskState, cfg: Config) -> WriteCheck:
    """The invoice is exactly the fields this task extracted from a document it found and read."""
    invoice = args.get("invoice")
    extracts = [s for s in _done(state, "extract_fields") if s.result.data.get("fields") == invoice]
    if not extracts:
        return "the invoice to enter is not the output of an extract_fields step of this task", None
    problems = [_extracted_from_document(s, invoice, state, cfg) for s in reversed(extracts)]
    return (None if None in problems else problems[0]), None


def _process_invoice_plan(spec: TaskSpec) -> list[Step]:
    find = {"query": spec.vendor}
    if spec.invoice_number:
        find["invoice_number"] = spec.invoice_number
    return [
        Step(id="s1", tool="find_documents", args=find,
             purpose=f"find the {'requested' if spec.invoice_number else 'latest'} invoice from {spec.vendor}"),
        Step(id="s2", tool="read_document", args={"path": ref("s1.path")}, purpose="read the invoice"),
        Step(id="s3", tool="extract_fields", args={"text": ref("s2.text")},
             purpose="extract and validate the invoice fields"),
        Step(id="s4", tool="app_create", args={"invoice": ref("s3.fields")},
             purpose="enter the invoice into the company app"),
    ]


def _describe_invoice_entry(state: TaskState) -> str:
    inv, f = state.facts.get("invoice", {}), state.facts
    due = f"due {inv['due_date']}" if inv.get("due_date") else "no due date"
    return (f"{inv.get('vendor')} {inv.get('invoice_number')} ({inv.get('amount')} {inv.get('currency')}, {due}) "
            f"is record #{f.get('record_id')} in the company app ({f.get('write_outcome')}); "
            f"verified against the app and the source document")


# --- mark_invoice_paid ----------------------------------------------------------------------

PAID = {"status": "paid"}
_SEARCH_ID = ("id", "record.id")


def _paid_lineage(step: Step, earlier: dict[str, Step]) -> list[str]:
    errors = []
    search = _from(step.args.get("id"), earlier, "app_search", _SEARCH_ID)
    if search is None:
        get = _from(step.args.get("id"), earlier, "app_get", ("record.id",))
        search = get and _from(get.args.get("id"), earlier, "app_search", _SEARCH_ID)
    if search is None:
        errors.append('app_update.id must be {"$ref": "<app_search step>.id"}: the record this task searched '
                      "for, never a written-out id")
    elif search.args.get("pick") != "latest":
        errors.append(f'app_search step {search.id} selects the record to update, so it needs "pick": "latest"')
    if step.args.get("changes") != PAID:
        errors.append(f"app_update.changes must be exactly {json.dumps(PAID)}: this task changes nothing else")
    return errors


def _paid_provenance(args: dict[str, Any], state: TaskState, cfg: Config) -> WriteCheck:
    """Only the status changes, and only on the record a search of this task selected."""
    if args.get("changes") != PAID:
        return (f"this task only sets {json.dumps(PAID)}, not {json.dumps(args.get('changes'), sort_keys=True)}",
                None)
    search = next((s for s in reversed(_done(state, "app_search"))
                   if isinstance(s.result.data.get("record"), dict) and s.result.data.get("id") == args.get("id")),
                  None)
    if search is None:
        return f"record #{args.get('id')} is not the record a search of this task selected", None
    if not (state.spec and state.spec.invoice_number) and search.args.get("invoice_number") is not None:
        return (f"the request asks for the latest invoice, but search step {search.id} picked invoice "
                f"{search.args['invoice_number']!r}"), None
    record = search.result.data["record"]
    problem = _requested(state.spec, record.get("vendor"), record.get("invoice_number"),
                         f"record #{record.get('id')}")
    return problem, {k: record.get(k) for k in SHOWN_FIELDS}


def _mark_paid_plan(spec: TaskSpec) -> list[Step]:
    search = {"vendor": spec.vendor, "pick": "latest"}
    if spec.invoice_number:
        search["invoice_number"] = spec.invoice_number
    return [
        Step(id="s1", tool="app_search", args=search,
             purpose=f"find the {'requested' if spec.invoice_number else 'latest'} {spec.vendor} invoice in the app"),
        Step(id="s2", tool="app_update", args={"id": ref("s1.id"), "changes": {"status": "paid"}},
             purpose="mark it as paid"),
    ]


def _describe_mark_paid(state: TaskState) -> str:
    t, f = state.facts.get("target_record", {}), state.facts
    return (f"{t.get('vendor')} {t.get('invoice_number')} (record #{t.get('id')}, {t.get('amount')} "
            f"{t.get('currency')}) is marked paid in the company app: {f.get('write_outcome')}; "
            f"verified against the app")


INTENTS: dict[str, IntentDef] = {
    "process_invoice": IntentDef(
        name="process_invoice",
        description="find a vendor's invoice in the documents folder, extract its fields and enter it "
                    "into the company app",
        stated=(re.compile(r"\b(?:enter|process|book|input|key\s+in|add|register|import|capture|post)"
                           r"(?:s|es|ed|ing)?\b", re.I), INVOICE_NAMED),
        required_params=("vendor",),
        required_tools=("app_create",),
        writes={"app_create": WriteRule(plan=_invoice_lineage, run=_invoice_provenance)},
        selects=_selects("find_documents", "query"),
        template=_process_invoice_plan,
        verify=verify_invoice_entry,
        describe=_describe_invoice_entry,
        example=TaskSpec(raw_request="Enter the latest invoice from Globex Ltd", intent="process_invoice",
                         vendor="Globex Ltd"),
    ),
    "mark_invoice_paid": IntentDef(
        name="mark_invoice_paid",
        description="mark a vendor's invoice that is already in the company app as paid",
        stated=(re.compile(r"\b(?:mark|set|flag|record)\w*\b.*\bpaid\b", re.I | re.S),),
        required_params=("vendor",),
        required_tools=("app_update",),
        writes={"app_update": WriteRule(plan=_paid_lineage, run=_paid_provenance)},
        selects=_selects("app_search", "vendor"),
        template=_mark_paid_plan,
        verify=verify_mark_paid,
        describe=_describe_mark_paid,
        example=TaskSpec(raw_request="Mark the latest Globex Ltd invoice as paid", intent="mark_invoice_paid",
                         vendor="Globex Ltd"),
    ),
}
