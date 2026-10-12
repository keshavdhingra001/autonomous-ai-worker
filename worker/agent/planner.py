"""Plans: building them, checking them, and wiring step outputs into later steps.

A step argument may be a reference to an earlier step's output, `{"$ref": "s1.path"}`, anywhere in
its arguments (nested values included). Every plan, whoever wrote it, passes `validate_plan` before
anything runs; a plan the code would reject is never executed.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from typing import Annotated, Any

from pydantic import TypeAdapter, ValidationError

from worker.agent.intents import IntentDef
from worker.config import Config
from worker.schemas import Plan, Step, TaskSpec
from worker.tools.base import Registry, user_only_args

REF = "$ref"
_REF_FORMAT = re.compile(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_.]+")


class RefError(Exception):
    pass


class PlanError(Exception):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def _is_ref(value: Any) -> bool:
    return isinstance(value, dict) and len(value) == 1 and isinstance(value.get(REF), str)


def iter_refs(value: Any) -> Iterator[str]:
    if _is_ref(value):
        yield value[REF]
    elif isinstance(value, dict):
        for v in value.values():
            yield from iter_refs(v)
    elif isinstance(value, list):
        for v in value:
            yield from iter_refs(v)


def resolve_refs(value: Any, steps_by_id: dict[str, Step]) -> Any:
    """Replace every reference with the referenced output of a finished step."""
    if _is_ref(value):
        target = value[REF]
        step_id, _, path = target.partition(".")
        step = steps_by_id.get(step_id)
        if step is None or step.status != "done" or step.result is None:
            state = "does not exist" if step is None else f"is {step.status}"
            raise RefError(f"{target}: step {step_id} {state}")
        out: Any = step.result.data
        for key in path.split("."):
            if not isinstance(out, dict) or key not in out:
                available = ", ".join(out) if isinstance(out, dict) else type(out).__name__
                raise RefError(f"{target}: no output {key!r} (available: {available})")
            out = out[key]
        return out
    if isinstance(value, dict):
        return {k: resolve_refs(v, steps_by_id) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_refs(v, steps_by_id) for v in value]
    return value


def validate_plan(plan: Plan, registry: Registry, intent: IntentDef, max_steps: int,
                  prior: Sequence[Step] = ()) -> list[str]:
    """Every reason the plan cannot run, or [] when it is valid.

    `prior` are steps that already ran (when replanning): new steps may reference them, must not
    reuse their ids, and they count towards the intent's required tools.
    """
    errors: list[str] = []
    if not plan.steps:
        return ["the plan has no steps"]
    if len(plan.steps) > max_steps:
        errors.append(f"the plan has {len(plan.steps)} steps; the limit is {max_steps}")

    known = {s.id: s.tool for s in prior}
    for step in plan.steps:
        where = f"step {step.id}"
        if step.id in known:
            errors.append(f"{where}: duplicate step id")
        if step.tool not in registry:
            errors.append(f"{where}: unknown tool {step.tool!r}")
            known[step.id] = step.tool
            continue
        tool = registry.get(step.tool)
        fields = tool.Args.model_fields
        for name in sorted(set(step.args) - set(fields)):
            errors.append(f"{where}: {step.tool} has no argument {name!r}")
        for name in sorted(set(step.args) & user_only_args(tool.Args)):
            errors.append(f"{where}: {name!r} can only be set by the user's answer, not by a plan")
        for name, field in fields.items():
            if field.is_required() and name not in step.args:
                errors.append(f"{where}: missing required argument {name!r}")

        for name, value in step.args.items():
            if name not in fields:
                continue
            refs = list(iter_refs(value))
            for target in refs:
                errors += _check_ref(where, target, known, registry)
            if not refs:
                field = fields[name]
                adapter = TypeAdapter(Annotated[field.annotation, *field.metadata] if field.metadata
                                      else field.annotation)
                try:
                    adapter.validate_python(value)
                except ValidationError as exc:
                    msg = "; ".join(e["msg"] for e in exc.errors()[:2])
                    errors.append(f"{where}: argument {name!r}={value!r} is invalid: {msg}")
        known[step.id] = step.tool

    used = {s.tool for s in prior} | {s.tool for s in plan.steps}
    for tool_name in intent.required_tools:
        if tool_name not in used:
            errors.append(f"the plan never calls {tool_name}, which this task requires")
    return errors


def _check_ref(where: str, target: str, earlier: dict[str, str], registry: Registry) -> list[str]:
    if not _REF_FORMAT.fullmatch(target):
        return [f"{where}: reference {target!r} must look like 'step_id.output'"]
    step_id, _, path = target.partition(".")
    if step_id not in earlier:
        return [f"{where}: reference {target!r} must point to an earlier step"]
    tool_name = earlier[step_id]
    if tool_name in registry:
        outputs = registry.get(tool_name).outputs
        key = path.split(".")[0]
        if outputs and key not in outputs:
            return [f"{where}: {tool_name} has no output {key!r} (outputs: {', '.join(outputs)})"]
    return []


def template_plan(spec: TaskSpec, intent: IntentDef, registry: Registry, cfg: Config) -> Plan:
    plan = Plan(steps=intent.template(spec), source="template")
    errors = validate_plan(plan, registry, intent, cfg.budgets.max_steps)
    if errors:
        raise PlanError(errors)
    return plan


def make_plan(spec: TaskSpec, intent: IntentDef, registry: Registry, cfg: Config) -> Plan:
    return template_plan(spec, intent, registry, cfg)
