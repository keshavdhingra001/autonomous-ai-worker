"""A scripted stand-in for the model chain, with the same session() interface as LLMClient."""

from __future__ import annotations

from collections import defaultdict

from pydantic import ValidationError

from worker.llm.client import LLMUnavailable, parse_json


class FakeLLM:
    """`replies` maps a role to the replies it gives, in order: dicts, raw strings, or exceptions.

    A role with no replies left is unavailable, like a provider chain that is down.
    """

    def __init__(self, replies: dict[str, list], provider: str = "fake"):
        self.replies = defaultdict(list, {role: list(r) for role, r in replies.items()})
        self.provider = provider
        self.prompts: list[tuple[str, str, str]] = []  # (role, system, user)
        self.avoided: list[tuple[str, str | None]] = []  # (role, provider the caller asked to avoid)

    def session(self, state, log_dir, trace):
        return FakeSession(self, state)


class FakeSession:
    def __init__(self, llm: FakeLLM, state):
        self.llm = llm
        self.state = state

    def available(self, role: str) -> bool:
        return bool(self.llm.replies[role])

    def forget(self, role, system, user, schema):
        pass  # nothing is cached

    def complete_json(self, role, system, user, schema, avoid=None):
        self.llm.prompts.append((role, system, user))
        self.llm.avoided.append((role, avoid))
        if not self.llm.replies[role]:
            raise LLMUnavailable(f"no scripted reply for {role}")
        reply = self.llm.replies[role].pop(0)
        self.state.usage["critic_calls" if role == "critic" else "llm_calls"] += 1
        if isinstance(reply, Exception):
            raise reply
        try:
            return schema.model_validate(parse_json(reply) if isinstance(reply, str) else reply), self.llm.provider
        except (ValueError, ValidationError) as exc:
            raise LLMUnavailable(f"invalid scripted reply: {exc}") from None
