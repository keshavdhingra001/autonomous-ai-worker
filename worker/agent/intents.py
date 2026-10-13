"""The tasks the worker supports.

An intent is everything task-specific in one place: which parameters the request must supply, which
tools a valid plan must use, a template plan (also the fallback when no model can plan), how to
verify the outcome, and how to describe it. The executor itself knows nothing about invoices, so a
new task type is a new entry here plus its verifier.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from worker.agent.verifier import verify_invoice_entry, verify_mark_paid
from worker.config import Config
from worker.schemas import Step, TaskSpec, TaskState, Verification


@dataclass(frozen=True)
class IntentDef:
    name: str
    description: str
    required_params: tuple[str, ...]
    required_tools: tuple[str, ...]
    template: Callable[[TaskSpec], list[Step]]
    verify: Callable[[TaskState, Config], Verification]
    describe: Callable[[TaskState], str]
    example: TaskSpec  # a request of this kind; with its template plan, the worked example a model plans from


def ref(target: str) -> dict[str, str]:
    return {"$ref": target}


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
        required_params=("vendor",),
        required_tools=("app_create",),
        template=_process_invoice_plan,
        verify=verify_invoice_entry,
        describe=_describe_invoice_entry,
        example=TaskSpec(raw_request="Enter the latest invoice from Globex Ltd", intent="process_invoice",
                         vendor="Globex Ltd"),
    ),
    "mark_invoice_paid": IntentDef(
        name="mark_invoice_paid",
        description="mark a vendor's invoice that is already in the company app as paid",
        required_params=("vendor",),
        required_tools=("app_update",),
        template=_mark_paid_plan,
        verify=verify_mark_paid,
        describe=_describe_mark_paid,
        example=TaskSpec(raw_request="Mark the latest Globex Ltd invoice as paid", intent="mark_invoice_paid",
                         vendor="Globex Ltd"),
    ),
}
