"""Tool interface and registry.

A tool is a small class with a typed argument model, a declared side effect, and a `run` method that
always returns a ToolResult (never raises for expected failures). The registry turns the tools into
the catalog the planner sees, so adding a tool never requires touching the planner or executor.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

import httpx
from pydantic import BaseModel

from worker.config import Config
from worker.schemas import TaskState, ToolResult

USER_ONLY = {"user_only": True}  # json_schema_extra marker: only a user's answer may set this arg


@dataclass
class ToolContext:
    cfg: Config
    http: httpx.Client  # client for the company app
    llm: Any | None = None  # per-task LLM session, or None when running without models
    state: TaskState | None = None
    emit: Callable[..., None] = field(default=lambda event, **fields: None)
    # a write tool calls this right before its request leaves, with the record as it just read it (None: no
    # record yet); the executor saves it to disk first, so a resume can tell whether the write landed
    sending: Callable[[dict[str, Any] | None], None] = field(default=lambda before: None)


class Tool:
    name: ClassVar[str]
    description: ClassVar[str]
    Args: ClassVar[type[BaseModel]]
    outputs: ClassVar[dict[str, str]] = {}
    side_effect: ClassVar[Literal["read", "write"]] = "read"
    idempotent: ClassVar[bool] = True  # safe to run again with the same args
    # a cheap read of live data (no model call): read again right before a write that depends on it
    refresh_before_write: ClassVar[bool] = False

    def run(self, args: Any, ctx: ToolContext) -> ToolResult:
        raise NotImplementedError

    def reconcile(self, args: Any, before: dict[str, Any] | None, ctx: ToolContext) -> ToolResult | None:
        """For a write that was sent (see ToolContext.sending) but whose outcome was lost: read the app.
        An ok result when the write landed, an error when that cannot be told, None when it did not land
        (the step then runs again the normal way)."""
        return None


def user_only_args(model: type[BaseModel]) -> set[str]:
    return {
        name for name, f in model.model_fields.items()
        if isinstance(f.json_schema_extra, dict) and f.json_schema_extra.get("user_only")
    }


def _type_name(annotation: Any) -> str:
    return getattr(annotation, "__name__", None) or str(annotation).replace("typing.", "")


class Registry:
    def __init__(self, tools: list[Tool]):
        self._tools = {t.name: t for t in tools}

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"unknown tool {name!r}; available: {', '.join(self._tools)}")
        return self._tools[name]

    def catalog(self) -> list[dict[str, Any]]:
        """Compact, model-friendly description of every tool (user-only args are hidden)."""
        out = []
        for t in self._tools.values():
            hidden = user_only_args(t.Args)
            args = {}
            for name, f in t.Args.model_fields.items():
                if name in hidden:
                    continue
                req = "required" if f.is_required() else f"optional, default {f.default!r}"
                args[name] = f"{_type_name(f.annotation)} ({req}) {f.description or ''}".strip()
            out.append({"name": t.name, "description": t.description, "side_effect": t.side_effect,
                        "args": args, "outputs": t.outputs})
        return out


def default_registry() -> Registry:
    from worker.tools.company_app import AppCreate, AppGet, AppSearch, AppUpdate
    from worker.tools.extract import ExtractFields
    from worker.tools.files import FindDocuments, ReadDocument

    return Registry([FindDocuments(), ReadDocument(), ExtractFields(),
                     AppSearch(), AppGet(), AppCreate(), AppUpdate()])
