"""One client for every OpenAI-compatible chat API (Gemini, Groq, OpenRouter, Ollama, LM Studio).

The model only ever advises: replies must be a JSON object that validates against a pydantic schema,
and every caller has a deterministic fallback for `LLMUnavailable`. Providers are asked in config
order, the preferred group first (`prefer` / LLM_PREFER: cloud or local). Per provider:

  timeout                     → next provider
  connection error            → next provider, and skip this one for 30 s (e.g. a local server that is off)
  429                         → wait and retry once if Retry-After ≤ 10 s, else next provider, and skip this
                                one for Retry-After seconds (60 s if not given, at most 15 min)
  5xx                         → retry once after 1 s, else next provider
  401 / 403 / 404             → next provider, and skip this one for the rest of the process
  reply not valid JSON/schema → one repair turn with the validation error, then next provider

Plans are written only by the group that `planning()` picks (local, cloud, or neither: the template).

Network calls count against the task's budget (cache hits are free). Replies are cached on disk by
prompt, and every call is logged to runs/<task>/llm/NNN-<role>-<provider>.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from worker.config import Config, ProviderCfg
from worker.schemas import TaskState

MAX_RETRY_AFTER_S = 10.0
REST_RATE_LIMITED_S = 60.0
MAX_REST_S = 900.0
REST_UNREACHABLE_S = 30.0
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)
_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)  # reasoning that some local models put in the reply


class LLMUnavailable(Exception):
    pass


class _ProviderFailed(Exception):
    pass


def parse_json(raw: str) -> Any:
    """The JSON object in a model reply, tolerating code fences, text around it, and closing brackets
    left off at the end (small local models often stop one `}` short). The result is validated
    against a schema afterwards like any other reply."""
    text = _FENCE.sub("", _THINK.sub("", raw).strip())
    start, end = text.find("{"), text.rfind("}")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    try:
        if end <= start:
            raise ValueError("no JSON object in the reply")
        return json.loads(text[start: end + 1])
    except ValueError:
        closed = _close_brackets(text[start:])
        if closed is None:
            raise
        return json.loads(closed)


def _close_brackets(text: str) -> str | None:
    """`text` with the brackets still open at its end closed, or None if it is not simply cut short."""
    stack: list[str] = []
    in_string = escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]" and (not stack or stack.pop() != ("{" if ch == "}" else "[")):
            return None
    if in_string or not stack:
        return None
    return text.rstrip().rstrip(",") + "".join("}" if c == "{" else "]" for c in reversed(stack))


def _retry_after(r: httpx.Response) -> float | None:
    try:
        return float(r.headers.get("retry-after", ""))
    except ValueError:
        return None


def _short_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'reply'}: {e['msg']}" for e in exc.errors()[:5])
    return str(exc)[:300]


def provider_order(cfg: Config) -> list[ProviderCfg]:
    """The enabled providers in the order they are asked: the preferred group first, config order within."""
    local_first = cfg.llm.prefer == "local"
    return sorted((p for p in cfg.llm.providers if p.enabled), key=lambda p: p.local != local_first)


def planning(cfg: Config) -> str:
    """Who writes plans: "local", "cloud" or "template" (no model; the intent's built-in template).

    With planner = "auto": local models plan only when no cloud model is set up, so a local-only setup
    works offline end to end; the cloud plans when it is set up and preferred; and with local models
    first and the cloud as backup, the template is used, which skips the slow local planning call
    (LLM_PLANNER=cloud lets the cloud plan instead). A plan that is not valid always falls back to
    the template.
    """
    if cfg.llm.planner != "auto":
        return cfg.llm.planner
    groups = {p.local for p in cfg.llm.providers if p.enabled and "plan" in p.roles}
    if groups == {True}:
        return "local"
    if groups == {False} or (groups and cfg.llm.prefer == "cloud"):
        return "cloud"
    return "template"


class LLMClient:
    """Process-wide: holds the HTTP client, the cache, and which providers are ruled out or resting."""

    def __init__(self, cfg: Config, *, offline: bool = False, transport: httpx.BaseTransport | None = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        self.cfg = cfg
        self.offline = offline
        self.providers = provider_order(cfg)
        self.planning = planning(cfg)
        self.disabled: dict[str, str] = {}
        self.resting: dict[str, float] = {}  # provider -> clock() time until which it is skipped
        self.sleep = sleep
        self.clock = clock
        self.http = httpx.Client(transport=transport)
        self.cache_dir = cfg.paths.llm_cache_dir

    def session(self, state: TaskState, log_dir: Path, trace) -> LLMSession:
        return LLMSession(self, state, log_dir, trace)

    def usable(self, p: ProviderCfg) -> bool:
        return p.name not in self.disabled and self.resting.get(p.name, 0.0) <= self.clock()

    def serves(self, p: ProviderCfg, role: str) -> bool:
        """Whether `p` takes `role`: one of its roles, and for "plan" also in the group that plans."""
        if role not in p.roles:
            return False
        return role != "plan" or self.planning == ("local" if p.local else "cloud")

    def has_role(self, role: str) -> bool:
        return any(self.serves(p, role) and self.usable(p) for p in self.providers)

    def rest(self, name: str, seconds: float) -> None:
        self.resting[name] = self.clock() + min(seconds, MAX_REST_S)

    # --- cache ----------------------------------------------------------------------------

    def cache_key(self, role: str, system: str, user: str, schema: type[BaseModel]) -> str:
        blob = json.dumps([role, system, user, schema.model_json_schema()], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def cache_get(self, key: str) -> dict | None:
        path = self.cache_dir / f"{key}.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def cache_put(self, key: str, entry: dict) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{key}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    def cache_drop(self, key: str) -> None:
        (self.cache_dir / f"{key}.json").unlink(missing_ok=True)


class LLMSession:
    """Per task: enforces the call budget and writes the call log."""

    def __init__(self, client: LLMClient, state: TaskState, log_dir: Path, trace):
        self.client = client
        self.state = state
        self.log_dir = log_dir
        self.trace = trace
        self.waited_s = 0.0  # time spent waiting on providers; the task's time limit does not count it

    def _budget(self, role: str) -> tuple[str, int]:
        if role == "critic":
            return "critic_calls", self.client.cfg.llm.max_critic_calls
        return "llm_calls", self.client.cfg.budgets.max_llm_calls

    def available(self, role: str) -> bool:
        if self.client.offline:
            return True  # replies may be cached; a miss raises LLMUnavailable
        counter, limit = self._budget(role)
        return self.state.usage.get(counter, 0) < limit and self.client.has_role(role)

    def forget(self, role: str, system: str, user: str, schema: type[BaseModel]) -> None:
        """Drop a cached reply that the caller rejected."""
        self.client.cache_drop(self.client.cache_key(role, system, user, schema))

    def complete_json(self, role: str, system: str, user: str, schema: type[BaseModel],
                      avoid: str | None = None) -> tuple[BaseModel, str]:
        """Ask for a JSON object matching `schema`. Returns (object, provider name)."""
        key = self.client.cache_key(role, system, user, schema)
        hit = self.client.cache_get(key)
        # outside a replay, a cached reply counts only if its provider may still take the role
        # (a plan cached by a local model is not used once the cloud plans, and the other way round)
        if hit is not None and not self.client.offline and not any(
                p.name == hit.get("provider") and self.client.serves(p, role) for p in self.client.cfg.llm.providers):
            hit = None
        if hit is not None:
            try:
                obj = schema.model_validate(hit["parsed"])
                self._log(role, hit["provider"], {"cached": True, "system": system, "user": user,
                                                  "parsed": hit["parsed"]})
                self.trace.emit("llm_call", role=role, provider=hit["provider"], cached=True)
                return obj, hit["provider"]
            except (KeyError, ValidationError):
                pass
        if self.client.offline:
            raise LLMUnavailable("offline mode and no cached reply for this prompt")

        candidates = [p for p in self.client.providers if self.client.serves(p, role) and self.client.usable(p)]
        if avoid:
            candidates.sort(key=lambda p: p.name == avoid)  # prefer a different provider, keep it as fallback
        if not candidates:
            resting = [p.name for p in self.client.providers if self.client.serves(p, role)
                       and p.name in self.client.resting and p.name not in self.client.disabled]
            why = f" ({', '.join(resting)} rate limited or unreachable, skipped for now)" if resting else ""
            raise LLMUnavailable(f"no model provider available for {role!r}{why}")
        errors = []
        for p in candidates:
            try:
                obj, raw = self._ask(p, role, system, user, schema)
            except _ProviderFailed as exc:
                errors.append(f"{p.name}: {exc}")
                continue
            self.client.cache_put(key, {"provider": p.name, "model": p.model, "parsed": obj.model_dump(mode="json"),
                                        "raw": raw})
            return obj, p.name
        raise LLMUnavailable("; ".join(errors))

    def _ask(self, p: ProviderCfg, role: str, system: str, user: str,
             schema: type[BaseModel]) -> tuple[BaseModel, str]:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for turn in (1, 2):
            raw, entry = self._chat(p, role, messages)
            try:
                obj = schema.model_validate(parse_json(raw))
            except (ValueError, ValidationError) as exc:
                entry["error"] = f"invalid reply: {_short_error(exc)}"
                self._log(role, p.name, entry, seq=entry["seq"])
                if turn == 2:
                    raise _ProviderFailed(f"reply still invalid after a repair turn: {_short_error(exc)}") from None
                messages += [{"role": "assistant", "content": raw},
                             {"role": "user", "content": f"That reply was not valid ({_short_error(exc)}). "
                                                         "Reply again with only the corrected JSON object."}]
                continue
            entry["parsed"] = obj.model_dump(mode="json")
            self._log(role, p.name, entry, seq=entry["seq"])
            return obj, raw
        raise AssertionError("unreachable")

    def _chat(self, p: ProviderCfg, role: str, messages: list[dict]) -> tuple[str, dict]:
        """One chat completion, with the provider's own retry rules. Returns (reply text, log entry)."""
        counter, limit = self._budget(role)
        headers = {"Authorization": f"Bearer {p.api_key.get_secret_value()}"} if p.api_key else {}
        body = {"model": p.model, "messages": messages, "temperature": 0}
        timeout = p.timeout_s or self.client.cfg.budgets.llm_timeout_s
        for attempt in (1, 2):
            if self.state.usage.get(counter, 0) >= limit:
                raise LLMUnavailable(f"model call budget used up ({limit} {counter.replace('_', ' ')})")
            self.state.usage[counter] = self.state.usage.get(counter, 0) + 1
            entry = {"provider": p.name, "model": p.model, "messages": messages, "attempt": attempt}
            t0 = time.monotonic()
            try:
                r = self.client.http.post(f"{p.base_url}/chat/completions", json=body, headers=headers,
                                          timeout=timeout)
            except httpx.HTTPError as exc:
                timed_out = isinstance(exc, httpx.TimeoutException)
                kind = "timeout" if timed_out else "connection error"
                if isinstance(exc, httpx.ConnectError):
                    self.state.usage[counter] -= 1  # refused before any model saw it: not a model call
                self._fail(role, p, entry, t0, kind)
                if not timed_out:
                    self._rest(p, REST_UNREACHABLE_S, kind)
                raise _ProviderFailed(kind) from None
            finally:
                self.waited_s += time.monotonic() - t0
            entry.update(status=r.status_code, latency_ms=round((time.monotonic() - t0) * 1000),
                         reply=r.text[:20_000])
            if r.status_code == 200:
                try:
                    content = r.json()["choices"][0]["message"]["content"]
                except (ValueError, KeyError, IndexError, TypeError):
                    content = None
                if not isinstance(content, str) or not content.strip():
                    self._fail(role, p, entry, t0, "empty or malformed completion")
                    raise _ProviderFailed("empty or malformed completion")
                entry["seq"] = self._log(role, p.name, entry)
                self.trace.emit("llm_call", role=role, provider=p.name, ms=entry["latency_ms"], status=200)
                return content, entry
            self._fail(role, p, entry, t0, f"HTTP {r.status_code}")
            if r.status_code == 429:
                wait = _retry_after(r)
                if attempt == 1 and wait is not None and wait <= MAX_RETRY_AFTER_S:
                    self.client.sleep(wait)
                    self.waited_s += wait
                    continue
                self._rest(p, wait if wait is not None else REST_RATE_LIMITED_S, "rate limited")
                raise _ProviderFailed("rate limited")
            if r.status_code >= 500:
                if attempt == 1:
                    self.client.sleep(1.0)
                    continue
                raise _ProviderFailed(f"HTTP {r.status_code}")
            if r.status_code in (401, 403, 404):
                hint = (f"HTTP {r.status_code}: check {p.api_key_env or 'the key'} and "
                        f"{p.name.upper()}_MODEL={p.model!r}")
                self.client.disabled[p.name] = hint
                self.trace.emit("llm_provider_disabled", provider=p.name, reason=hint)
                raise _ProviderFailed(hint)
            raise _ProviderFailed(f"HTTP {r.status_code}: {r.text[:200]}")
        raise _ProviderFailed("retries exhausted")

    def _rest(self, p: ProviderCfg, seconds: float, why: str) -> None:
        self.client.rest(p.name, seconds)
        self.trace.emit("llm_provider_resting", provider=p.name, reason=why, seconds=round(min(seconds, MAX_REST_S)))

    def _fail(self, role: str, p: ProviderCfg, entry: dict, t0: float, error: str) -> None:
        entry.setdefault("latency_ms", round((time.monotonic() - t0) * 1000))
        entry["error"] = error
        self._log(role, p.name, entry)
        self.trace.emit("llm_call", role=role, provider=p.name, ms=entry["latency_ms"], error=error)

    def _log(self, role: str, provider: str, entry: dict, seq: int | None = None) -> int:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if seq is None:
            seq = len(list(self.log_dir.glob("*.json"))) + 1
        path = self.log_dir / f"{seq:03d}-{role}-{provider}.json"
        path.write_text(json.dumps({"role": role, **entry}, ensure_ascii=False, indent=1, default=str),
                        encoding="utf-8")
        return seq
