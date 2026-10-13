"""Data contracts shared by every component.

These are the stable interfaces of the system: tools, planner, executor, verifier and reporter all
exchange these models and nothing else. Change them deliberately.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class FinalStatus(StrEnum):
    SUCCESS = "SUCCESS"  # outcome verified against the company app's real state
    PARTIAL = "PARTIAL"  # some changes confirmed, but not every goal verified
    FAILED = "FAILED"  # nothing changed, or what changed is wrong; reason always recorded
    NEEDS_INPUT = "NEEDS_INPUT"  # paused on a question or approval; resumable


Intent = Literal["process_invoice", "mark_invoice_paid", "unsupported"]


class TaskSpec(BaseModel):
    """What the user wants, in structured form."""

    raw_request: str
    intent: Intent
    vendor: str | None = None
    invoice_number: str | None = None
    missing: list[str] = Field(default_factory=list)
    source: Literal["llm", "rules"] = "rules"
    candidates: list[str] = Field(default_factory=list)  # intent "unsupported": the tasks to ask the user about
    refusal: str = ""  # intent "unsupported": why the request is refused (negated, destructive, ...)


class ToolError(BaseModel):
    type: str  # timeout | connection | http_5xx | rate_limited | not_found | invalid_input | conflict | ...
    message: str
    retryable: bool = False


class Option(BaseModel):
    """One answer to a question. Choosing it merges `args` into the paused step's arguments."""

    label: str
    args: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    status: Literal["ok", "error", "needs_input"]
    data: dict[str, Any] = Field(default_factory=dict)  # outputs other steps can reference
    facts: dict[str, Any] = Field(default_factory=dict)  # durable facts for the verifier/report
    error: ToolError | None = None
    question: str | None = None
    options: list[Option] = Field(default_factory=list)

    @classmethod
    def ok(cls, data: dict[str, Any] | None = None, facts: dict[str, Any] | None = None) -> ToolResult:
        return cls(status="ok", data=data or {}, facts=facts or {})

    @classmethod
    def fail(cls, type: str, message: str, retryable: bool = False) -> ToolResult:
        return cls(status="error", error=ToolError(type=type, message=message, retryable=retryable))

    @classmethod
    def ask(cls, question: str, options: list[Option]) -> ToolResult:
        return cls(status="needs_input", question=question, options=options)


StepStatus = Literal["pending", "running", "done", "failed"]


class Step(BaseModel):
    id: str
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)  # values may be {"$ref": "<step_id>.<field>"}
    purpose: str = ""
    status: StepStatus = "pending"
    attempts: int = 0
    result: ToolResult | None = None


class Plan(BaseModel):
    steps: list[Step]
    source: Literal["llm", "template"] = "template"
    provider: str | None = None


class Invoice(BaseModel):
    vendor: str
    invoice_number: str
    amount: Decimal
    currency: str
    invoice_date: date
    due_date: date | None = None


class Check(BaseModel):
    name: str
    passed: bool
    expected: Any = None
    actual: Any = None
    note: str = ""


class Verification(BaseModel):
    verdict: Literal["verified", "mismatch", "missing", "duplicate", "inconclusive"]
    checks: list[Check] = Field(default_factory=list)

    @property
    def failed_checks(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]


class PendingInput(BaseModel):
    kind: Literal["field", "choice", "approval"]
    question: str
    step_id: str | None = None
    field: str | None = None  # kind=field: TaskSpec attribute the answer fills
    options: list[Option] = Field(default_factory=list)
    fingerprint: str | None = None  # kind=approval: the exact write shown (worker.safety.policy.fingerprint)


Phase = Literal["understand", "plan", "execute", "verify", "done"]


class TaskState(BaseModel):
    """Everything about one task. Saved to disk after every transition so any run can resume."""

    task_id: str
    request: str
    created_at: str
    phase: Phase = "understand"
    status: FinalStatus | None = None  # None while still in progress
    reason: str = ""
    spec: TaskSpec | None = None
    plan: Plan | None = None
    facts: dict[str, Any] = Field(default_factory=dict)
    writes: list[dict[str, Any]] = Field(default_factory=list)  # confirmed side effects
    approvals: dict[str, Literal["approved", "denied"]] = Field(default_factory=dict)  # decisions, for the report
    approved_writes: dict[str, str] = Field(default_factory=dict)  # step id -> fingerprint of the approved write
    # step id -> a write as it was about to be sent (args, fingerprint, the record before); a resume reads the
    # app to tell whether it landed
    sent_writes: dict[str, dict[str, Any]] = Field(default_factory=dict)
    answers: list[dict[str, Any]] = Field(default_factory=list)
    pending: PendingInput | None = None
    verification: Verification | None = None
    notes: list[str] = Field(default_factory=list)  # decisions worth surfacing (fallbacks, waivers)
    usage: dict[str, int] = Field(
        default_factory=lambda: {"steps": 0, "replans": 0, "llm_calls": 0, "critic_calls": 0}
    )
