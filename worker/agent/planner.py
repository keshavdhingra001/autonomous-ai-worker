"""Plans: building them, checking them, and wiring step outputs into later steps.

A step argument may be a reference to an earlier step's output, `{"$ref": "s1.path"}`, anywhere in
its arguments (nested values included). Every plan, whoever wrote it, passes `validate_plan` before
anything runs; a plan the code would reject is never executed. Besides tools, arguments and
references, it checks the intent's rules: which writes the task may make, where their values must
come from (references to the right earlier steps, never written-out values), and that the plan
selects what the request asked for. A model-written plan that fails validation gets one repair turn
with the errors, then the intent's template is used instead.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import TypeAdapter, ValidationError

from worker.config import Config
from worker.llm.client import LLMUnavailable
from worker.llm.prompts import PlanReply, plan_prompt, plan_repair_prompt, replan_prompt
from worker.schemas import Plan, Step, TaskSpec, TaskState
from worker.tools.base import Registry, user_only_args

if TYPE_CHECKING:  # intents.py uses the reference helpers below
    from worker.agent.intents import IntentDef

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


def ref_target(value: Any) -> tuple[str, str] | None:
    """(step id, output path) when `value` is exactly one reference, else None."""
    if not _is_ref(value):
        return None
    step_id, _, path = value[REF].partition(".")
    return step_id, path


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
                  prior: Sequence[Step] = (), spec: TaskSpec | None = None) -> list[str]:
    """Every reason the plan cannot run, or [] when it is valid.

    `prior` are steps that already ran (when replanning): new steps may reference them, must not
    reuse their ids, and they count towards the intent's required tools and its write rules. With
    `spec`, new steps must also select what the request asked for.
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
    errors += _write_rules([*prior, *plan.steps], registry, intent)
    if spec is not None:
        for step in plan.steps:
            errors += [f"step {step.id}: {e}" for e in intent.selects(step, spec)]
    return errors


def _write_rules(steps: Sequence[Step], registry: Registry, intent: IntentDef) -> list[str]:
    """Every write is one the task makes, and its values come from the steps its rule names."""
    errors: list[str] = []
    earlier: dict[str, Step] = {}
    for step in steps:
        if step.tool in registry and registry.get(step.tool).side_effect == "write":
            rule = intent.writes.get(step.tool)
            if rule is None:
                errors.append(f"step {step.id}: a {intent.name} task never writes with {step.tool}")
            else:
                errors += [f"step {step.id}: {e}" for e in rule.plan(step, earlier)]
        earlier[step.id] = step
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
    errors = validate_plan(plan, registry, intent, cfg.budgets.max_steps, spec=spec)
    if errors:
        raise PlanError(errors)
    return plan


def _to_steps(reply: PlanReply) -> list[Step]:
    return [Step(id=s.id, tool=s.tool, args=s.args, purpose=s.purpose) for s in reply.steps]


def _ask_valid_plan(session, system: str, user: str, check) -> tuple[list[Step], str]:
    """Ask for a plan; if `check` finds problems, ask once more with them. Raises PlanError.

    A rejected plan is dropped from the reply cache, so a later run asks a model again instead of
    getting the same rejected plan back.
    """
    reply, provider = session.complete_json("plan", system, user, PlanReply)
    errors = check(_to_steps(reply))
    if errors:
        session.forget("plan", system, user, PlanReply)
        repair = plan_repair_prompt(user, reply, errors)
        reply, provider = session.complete_json("plan", system, repair, PlanReply)
        errors = check(_to_steps(reply))
        if errors:
            session.forget("plan", system, repair, PlanReply)
            raise PlanError(errors)
    return _to_steps(reply), provider


def llm_plan(spec: TaskSpec, intent: IntentDef, registry: Registry, cfg: Config, session) -> Plan:
    max_steps = cfg.budgets.max_steps
    system, user = plan_prompt(spec, registry.catalog(), intent.required_tools, max_steps,
                               intent.example, intent.template(intent.example))
    steps, provider = _ask_valid_plan(
        session, system, user, lambda st: validate_plan(Plan(steps=st), registry, intent, max_steps, spec=spec))
    return Plan(steps=steps, source="llm", provider=provider)


def make_plan(spec: TaskSpec, intent: IntentDef, registry: Registry, cfg: Config, session=None,
              notes: list[str] | None = None) -> Plan:
    """A model-written plan when a model is available and its plan is valid, else the template."""
    if session is not None and session.available("plan"):
        try:
            return llm_plan(spec, intent, registry, cfg, session)
        except (LLMUnavailable, PlanError) as exc:
            if notes is not None:
                notes.append(f"model plan not used ({exc}); used the {intent.name} template")
    return template_plan(spec, intent, registry, cfg)


def replan(state: TaskState, failed: Step, error: str, intent: IntentDef, registry: Registry, cfg: Config,
           session) -> tuple[list[Step], str]:
    """New steps to replace everything from the failed step on. Raises LLMUnavailable or PlanError."""
    ran = [s for s in state.plan.steps if s.status in ("done", "failed")]
    done = [s for s in ran if s.status == "done"]
    system, user = replan_prompt(state.spec, registry.catalog(), cfg.budgets.max_steps, done, failed, error)
    return _ask_valid_plan(session, system, user, lambda st: validate_plan(
        Plan(steps=st), registry, intent, cfg.budgets.max_steps, prior=ran, spec=state.spec))
