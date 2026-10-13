"""The model layer: provider fallback rules (mocked HTTP), and how the agent uses and distrusts models."""

import json

import httpx
import pytest
from pydantic import BaseModel, SecretStr

from tests.fakes import FakeLLM
from tests.test_scenarios import drive
from worker.agent.executor import Worker
from worker.agent.state import RunStore
from worker.config import load_config
from worker.llm.client import LLMClient, LLMUnavailable, parse_json, planning, provider_order
from worker.schemas import FinalStatus, TaskState

HAPPY = "Find the latest invoice from Acme Corp, extract amount and due date, enter it, confirm"
HOSTS = {"generativelanguage.googleapis.com": "gemini", "api.groq.com": "groq", "openrouter.ai": "openrouter"}

ACME_SNIPPETS = {"vendor": "ACME CORP", "invoice_number": "INV-1057", "invoice_date": "2026-09-28",
                 "due_date": "2026-10-28", "subtotal": "3,750.00", "tax": "500.00", "total": "4,250.00",
                 "currency": "USD"}


def ref(target):
    return {"$ref": target}


def plan(*steps):
    return {"steps": [{"id": i, "tool": t, "args": a} for i, t, a in steps]}


GOOD_PLAN = plan(("p1", "find_documents", {"query": "Acme Corp"}), ("p2", "read_document", {"path": ref("p1.path")}),
                 ("p3", "extract_fields", {"text": ref("p2.text")}), ("p4", "app_create", {"invoice": ref("p3.fields")}))


class Answer(BaseModel):
    answer: int


def chat(content: str, status: int = 200, **headers) -> httpx.Response:
    return httpx.Response(status, json={"choices": [{"message": {"content": content}}]}, headers=headers)


class Script:
    """MockTransport handler: scripted responses per provider, in order; records every request."""

    def __init__(self, **queues):
        self.queues = {name: list(items) for name, items in queues.items()}
        self.requests: list[tuple[str, dict]] = []
        self.auth: list[str | None] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        name = HOSTS[request.url.host]
        self.requests.append((name, json.loads(request.content)))
        self.auth.append(request.headers.get("authorization"))
        item = self.queues[name].pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def keyed(cfg):
    # the fallback tests script gemini as the first provider and groq as the next, whatever config.toml says
    cfg.llm.providers.sort(key=lambda p: p.name != "gemini")
    for p in cfg.llm.providers:
        p.api_key = SecretStr("test-key") if p.name in ("gemini", "groq") else None
    return cfg


def session(cfg, script, offline=False, sleeps=None, clock=None):
    client = LLMClient(cfg, offline=offline, transport=httpx.MockTransport(script),
                       sleep=(sleeps.append if sleeps is not None else lambda s: None),
                       **({"clock": clock} if clock else {}))
    store = RunStore(cfg.paths.runs_dir)
    state = TaskState(task_id=store.new_task_id(), request="r", created_at="now")
    return client.session(state, store.dir(state.task_id) / "llm", store.trace(state.task_id)), state


# --- client ---------------------------------------------------------------------------------

def test_parse_json_tolerates_fences_and_chatter():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! Here it is: {"a": {"b": 2}} Hope that helps.') == {"a": {"b": 2}}
    assert parse_json('<think>maybe {"a": 0}? no.</think>\n{"a": 1}') == {"a": 1}
    with pytest.raises(ValueError):
        parse_json("no json here")


def test_parse_json_closes_brackets_a_small_model_left_off():
    cut = '{\n "steps": [\n  {"id": "s1", "args": {"q": "a } [ \\" b"}},\n  {"id": "s2"}\n ]'  # no final }
    assert parse_json(cut) == {"steps": [{"id": "s1", "args": {"q": 'a } [ " b'}}, {"id": "s2"}]}
    assert parse_json('{"a": [1, 2') == {"a": [1, 2]}
    for broken in ('{"a": "unterminated', '{"a": [1}', '{"a": 1,, }'):
        with pytest.raises(ValueError):
            parse_json(broken)


def test_reply_is_validated_cached_and_logged(keyed):
    script = Script(gemini=[chat('```json\n{"answer": 42}\n```')])
    s, state = session(keyed, script)
    assert s.complete_json("plan", "sys", "user", Answer) == (Answer(answer=42), "gemini")
    assert s.complete_json("plan", "sys", "user", Answer)[0].answer == 42  # cache hit: no request
    assert len(script.requests) == 1 and state.usage["llm_calls"] == 1
    assert script.requests[0][1]["temperature"] == 0 and "response_format" not in script.requests[0][1]
    logs = sorted(p.name for p in s.log_dir.iterdir())
    assert logs == ["001-plan-gemini.json", "002-plan-gemini.json"]
    assert "test-key" not in (s.log_dir / logs[0]).read_text(encoding="utf-8")


def test_invalid_reply_gets_one_repair_turn(keyed):
    script = Script(gemini=[chat('{"answer": "lots"}'), chat('{"answer": 7}')])
    s, state = session(keyed, script)
    assert s.complete_json("plan", "sys", "user", Answer)[0].answer == 7
    repair = script.requests[1][1]["messages"][-1]["content"]
    assert "not valid" in repair and "answer" in repair
    assert state.usage["llm_calls"] == 2


def test_rejected_key_skips_the_provider_for_the_process(keyed):
    script = Script(gemini=[httpx.Response(401, text="bad key")], groq=[chat('{"answer": 1}'), chat('{"answer": 2}')])
    s, _ = session(keyed, script)
    assert s.complete_json("plan", "sys", "a", Answer) == (Answer(answer=1), "groq")
    assert "gemini" in s.client.disabled and "GEMINI_API_KEY" in s.client.disabled["gemini"]
    assert s.complete_json("plan", "sys", "b", Answer)[1] == "groq"
    assert [name for name, _ in script.requests] == ["gemini", "groq", "groq"]


def test_short_rate_limit_waits_and_retries(keyed):
    sleeps = []
    script = Script(gemini=[chat("", 429, **{"Retry-After": "2"}), chat('{"answer": 3}')])
    s, _ = session(keyed, script, sleeps=sleeps)
    assert s.complete_json("plan", "sys", "u", Answer)[1] == "gemini"
    assert sleeps == [2.0]


def test_long_rate_limit_moves_to_the_next_provider(keyed):
    sleeps = []
    script = Script(gemini=[chat("", 429, **{"Retry-After": "60"})], groq=[chat('{"answer": 3}')])
    s, _ = session(keyed, script, sleeps=sleeps)
    assert s.complete_json("plan", "sys", "u", Answer)[1] == "groq" and sleeps == []


def test_server_error_is_retried_once_then_next_provider(keyed):
    sleeps = []
    script = Script(gemini=[chat("", 503), chat("", 502)], groq=[chat('{"answer": 3}')])
    s, _ = session(keyed, script, sleeps=sleeps)
    assert s.complete_json("plan", "sys", "u", Answer)[1] == "groq" and sleeps == [1.0]


def test_timeout_moves_to_the_next_provider(keyed):
    script = Script(gemini=[httpx.ReadTimeout("slow")], groq=[chat('{"answer": 3}')])
    s, _ = session(keyed, script)
    assert s.complete_json("plan", "sys", "u", Answer)[1] == "groq"
    assert "gemini" not in s.client.resting  # a slow reply is not a sign the next one will be slow too


def test_all_providers_failing_raises_unavailable(keyed):
    script = Script(gemini=[chat("garbage"), chat("still garbage")], groq=[httpx.ConnectError("down")])
    s, _ = session(keyed, script)
    with pytest.raises(LLMUnavailable, match="gemini: reply still invalid.*groq: connection error"):
        s.complete_json("plan", "sys", "u", Answer)


def test_call_budget_is_enforced(keyed):
    keyed.budgets.max_llm_calls = 1
    script = Script(gemini=[chat("garbage")])
    s, state = session(keyed, script)
    with pytest.raises(LLMUnavailable, match="budget"):
        s.complete_json("plan", "sys", "u", Answer)
    assert state.usage["llm_calls"] == 1 and not s.available("plan")


def test_offline_mode_uses_the_cache_only(keyed):
    s, _ = session(keyed, Script(gemini=[chat('{"answer": 5}')]))
    s.complete_json("plan", "sys", "u", Answer)
    offline, state = session(keyed, Script(), offline=True)
    assert offline.complete_json("plan", "sys", "u", Answer)[0].answer == 5
    with pytest.raises(LLMUnavailable, match="offline"):
        offline.complete_json("plan", "sys", "other prompt", Answer)
    assert state.usage["llm_calls"] == 0


# --- provider order, local servers, resting -------------------------------------------------

def serve_locally(cfg, monkeypatch, *names):
    for p in cfg.llm.providers:
        if p.name in names:
            p.base_url = f"http://{p.name}.test/v1"
            monkeypatch.setitem(HOSTS, f"{p.name}.test", p.name)
    return cfg


def test_local_servers_come_after_cloud_unless_preferred(keyed, monkeypatch):
    serve_locally(keyed, monkeypatch, "ollama", "lmstudio")
    assert [p.name for p in provider_order(keyed)] == ["gemini", "groq", "ollama", "lmstudio"]
    keyed.llm.prefer = "local"
    assert [p.name for p in provider_order(keyed)] == ["ollama", "lmstudio", "gemini", "groq"]
    s, _ = session(keyed, Script(ollama=[chat('{"answer": 1}')]))
    assert s.complete_json("extract", "sys", "u", Answer)[1] == "ollama"


def test_prefer_comes_from_the_environment(monkeypatch):
    assert load_config(env_file=None).llm.prefer == "cloud"
    monkeypatch.setenv("LLM_PREFER", " Local ")
    assert load_config(env_file=None).llm.prefer == "local"
    monkeypatch.setenv("LLM_PREFER", "fast")
    with pytest.raises(ValueError, match="LLM_PREFER must be 'cloud' or 'local'"):
        load_config(env_file=None)


def test_local_server_key_is_optional_and_sent_when_set(cfg, monkeypatch):
    serve_locally(cfg, monkeypatch, "lmstudio")
    lmstudio = next(p for p in cfg.llm.providers if p.name == "lmstudio")
    assert lmstudio.enabled and lmstudio.api_key is None
    script = Script(lmstudio=[chat('{"answer": 1}'), chat('{"answer": 2}')])
    s, _ = session(cfg, script)
    assert s.complete_json("plan", "sys", "a", Answer)[1] == "lmstudio"
    lmstudio.api_key = SecretStr("lm-token")
    s.complete_json("plan", "sys", "b", Answer)
    assert script.auth == [None, "Bearer lm-token"]


def test_rate_limited_provider_rests_then_comes_back(keyed):
    now = [0.0]
    script = Script(gemini=[chat("", 429), chat("", 429, **{"Retry-After": "300"}), chat('{"answer": 9}')],
                    groq=[chat('{"answer": 1}'), chat('{"answer": 2}'), chat('{"answer": 3}'), chat('{"answer": 4}')])
    s, state = session(keyed, script, clock=lambda: now[0])
    assert s.complete_json("plan", "sys", "a", Answer)[1] == "groq"
    assert s.complete_json("plan", "sys", "b", Answer)[1] == "groq"  # gemini is not asked while it rests
    now[0] = 61.0  # 60 s by default
    assert s.complete_json("plan", "sys", "c", Answer)[1] == "groq"  # asked again; now it says 300 s
    now[0] = 300.0
    assert s.complete_json("plan", "sys", "d", Answer)[1] == "groq"
    now[0] = 362.0
    assert s.complete_json("plan", "sys", "e", Answer)[1] == "gemini"
    assert [n for n, _ in script.requests] == ["gemini", "groq", "groq", "gemini", "groq", "groq", "gemini"]
    assert state.usage["llm_calls"] == 7


def test_unreachable_local_server_is_skipped_for_a_while(cfg, monkeypatch):
    serve_locally(cfg, monkeypatch, "ollama", "lmstudio")
    cfg.llm.prefer = "local"
    script = Script(ollama=[httpx.ConnectError("refused")], lmstudio=[chat('{"answer": 1}'), chat('{"answer": 2}')])
    s, state = session(cfg, script)
    assert s.complete_json("plan", "sys", "a", Answer)[1] == "lmstudio"
    assert s.complete_json("plan", "sys", "b", Answer)[1] == "lmstudio"
    assert [n for n, _ in script.requests] == ["ollama", "lmstudio", "lmstudio"]
    assert state.usage["llm_calls"] == 2  # the refused connection reached no model, so it is not counted


def test_everything_resting_is_unavailable_and_says_why(keyed):
    s, _ = session(keyed, Script(gemini=[chat("", 429)], groq=[chat("", 429)]))
    with pytest.raises(LLMUnavailable, match="gemini: rate limited; groq: rate limited"):
        s.complete_json("plan", "sys", "a", Answer)
    assert not s.available("plan")
    with pytest.raises(LLMUnavailable, match=r"gemini, groq rate limited or unreachable"):
        s.complete_json("plan", "sys", "b", Answer)


# --- who plans: a local model, a cloud model, or the template -----------------------------------

@pytest.mark.parametrize("cloud, local, prefer, planner, expected", [
    (False, True, "cloud", "auto", "local"),       # local only: plans offline
    (True, False, "cloud", "auto", "cloud"),       # cloud only
    (True, True, "cloud", "auto", "cloud"),        # both, cloud first
    (True, True, "local", "auto", "template"),     # both, local first: no slow local planning call
    (True, True, "local", "cloud", "cloud"),       # cloud-assisted planning switched on
    (True, True, "cloud", "local", "local"),
    (True, True, "cloud", "template", "template"),
    (False, False, "cloud", "auto", "template"),   # no model at all
])
def test_planning_follows_the_setup(cfg, monkeypatch, cloud, local, prefer, planner, expected):
    if cloud:
        provider(cfg, "groq").api_key = SecretStr("k")
    if local:
        serve_locally(cfg, monkeypatch, "ollama")
    cfg.llm.prefer, cfg.llm.planner = prefer, planner
    assert planning(cfg) == expected


def test_planner_comes_from_the_environment(monkeypatch):
    assert load_config(env_file=None).llm.planner == "auto"
    monkeypatch.setenv("LLM_PLANNER", " Cloud ")
    assert load_config(env_file=None).llm.planner == "cloud"
    monkeypatch.setenv("LLM_PLANNER", "fast")
    with pytest.raises(ValueError, match="LLM_PLANNER must be"):
        load_config(env_file=None)


def provider(cfg, name):
    return next(p for p in cfg.llm.providers if p.name == name)


MARK_PAID_PLAN = plan(("p1", "app_search", {"vendor": "Acme Corp", "pick": "latest"}),
                      ("p2", "app_update", {"id": ref("p1.id"), "changes": {"status": "paid"}}))


def models(intent="process_invoice", down=()):
    """MockTransport handler that answers every role like a model; records (provider, role) per answer.

    Providers in `down` refuse the connection, like a server that is off or a laptop that is offline.
    """
    calls = []

    def reply(request):
        name = HOSTS[request.url.host]
        if name in down:
            raise httpx.ConnectError("refused")
        system = json.loads(request.content)["messages"][0]["content"]
        if "classify" in system:
            role, body = "understand", {"intent": intent, "vendor": "Acme Corp", "invoice_number": None}
        elif "plan a business task" in system:
            role, body = "plan", GOOD_PLAN if intent == "process_invoice" else MARK_PAID_PLAN
        else:
            role, body = "extract", ACME_SNIPPETS
        calls.append((name, role))
        return chat(json.dumps(body))

    return calls, httpx.MockTransport(reply)


def test_local_only_setup_runs_offline_end_to_end(cfg, app_server, monkeypatch):
    """No cloud key at all: the local model understands, plans and extracts; nothing else is contacted."""
    serve_locally(cfg, monkeypatch, "ollama")
    assert not any(p.api_key for p in cfg.llm.providers)
    calls, transport = models()
    state = Worker(cfg, llm=LLMClient(cfg, transport=transport)).start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert (state.spec.source, state.plan.source, state.plan.provider, state.facts["extractor"]) == (
        "llm", "llm", "ollama", "llm:ollama")
    assert calls == [("ollama", "understand"), ("ollama", "plan"), ("ollama", "extract")]

    calls, transport = models("mark_invoice_paid")
    state, _ = drive(Worker(cfg, llm=LLMClient(cfg, transport=transport)), "Mark the latest Acme Corp invoice as paid",
                     "approve", expect_questions=["approval"])
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert (state.plan.source, state.plan.provider) == ("llm", "ollama") and app_server.invoices()[0]["status"] == "paid"
    assert calls == [("ollama", "understand"), ("ollama", "plan")]


def test_local_only_setup_with_the_server_off_still_completes(cfg, app_server, monkeypatch):
    serve_locally(cfg, monkeypatch, "ollama")
    calls, transport = models(down=("ollama",))
    state = Worker(cfg, llm=LLMClient(cfg, transport=transport)).start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert (state.spec.source, state.plan.source, state.facts["extractor"]) == ("rules", "template", "rules")
    assert calls == [] and state.usage["llm_calls"] == 0  # a refused connection is not a model call


def test_local_first_with_cloud_backup_plans_with_the_template(keyed, app_server, monkeypatch):
    serve_locally(keyed, monkeypatch, "ollama")
    keyed.llm.prefer = "local"
    calls, transport = models()
    state = Worker(keyed, llm=LLMClient(keyed, transport=transport)).start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert state.plan.source == "template" and state.facts["extractor"] == "llm:ollama"
    assert calls == [("ollama", "understand"), ("ollama", "extract")]  # no planning call at all


def test_cloud_assisted_planning_with_local_first(keyed, app_server, monkeypatch):
    serve_locally(keyed, monkeypatch, "ollama")
    keyed.llm.prefer, keyed.llm.planner = "local", "cloud"
    calls, transport = models()
    state = Worker(keyed, llm=LLMClient(keyed, transport=transport)).start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert (state.plan.source, state.plan.provider) == ("llm", "gemini")
    assert calls == [("ollama", "understand"), ("gemini", "plan"), ("ollama", "extract")]


def test_cloud_first_and_offline_falls_back_to_local_reading_and_the_template(keyed, app_server, monkeypatch):
    """Keys are set but the laptop is offline: the local model reads, the template plans."""
    serve_locally(keyed, monkeypatch, "ollama")
    calls, transport = models(down=("gemini", "groq"))
    state = Worker(keyed, llm=LLMClient(keyed, transport=transport)).start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert state.plan.source == "template" and state.facts["extractor"] == "llm:ollama"
    assert calls == [("ollama", "understand"), ("ollama", "extract")]


def test_a_plan_cached_from_a_local_model_is_not_reused_once_the_cloud_plans(cfg, app_server, monkeypatch):
    serve_locally(cfg, monkeypatch, "ollama")
    _, transport = models()
    assert Worker(cfg, llm=LLMClient(cfg, transport=transport)).start(HAPPY).plan.provider == "ollama"
    provider(cfg, "groq").api_key = SecretStr("k")  # a cloud key is added: the cloud plans from now on
    calls, transport = models()
    state = Worker(cfg, llm=LLMClient(cfg, transport=transport)).start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert state.plan.provider == "groq" and calls == [("groq", "plan")]  # reading and extraction were cached


def test_cloud_replies_cached_earlier_are_reused_after_the_key_is_removed(cfg, app_server, monkeypatch):
    """Replies are cached by prompt: once the cloud key is gone, reading and extraction still come
    from cached cloud replies (no request is sent, the log says cached), but a cloud plan is not reused."""
    serve_locally(cfg, monkeypatch, "ollama")
    provider(cfg, "groq").api_key = SecretStr("k")
    _, transport = models()
    assert Worker(cfg, llm=LLMClient(cfg, transport=transport)).start(HAPPY).plan.provider == "groq"

    provider(cfg, "groq").api_key = None  # local only from now on
    calls, transport = models()
    state = Worker(cfg, llm=LLMClient(cfg, transport=transport)).start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert calls == [("ollama", "plan")] and state.plan.provider == "ollama"
    logs = {f.name: json.loads(f.read_text(encoding="utf-8"))
            for f in (cfg.paths.runs_dir / state.task_id / "llm").iterdir()}
    assert sorted(logs) == ["001-understand-groq.json", "002-plan-ollama.json", "003-extract-groq.json"]
    assert logs["001-understand-groq.json"]["cached"] and logs["003-extract-groq.json"]["cached"]
    assert state.facts["extractor"] == "llm:groq"


def test_the_planning_example_is_a_task_of_the_same_kind(cfg, app_server):
    """A small model copies the example: a mark-paid task once got the invoice-entry example and its
    plans were rejected every time."""
    llm = FakeLLM({"plan": [MARK_PAID_PLAN]})
    Worker(cfg, llm=llm).start("Mark the latest Acme Corp invoice as paid")
    example = next(system for role, system, _ in llm.prompts if role == "plan").split("Example. Task:")[1]
    assert '"mark_invoice_paid"' in example and "app_update" in example and "find_documents" not in example


def test_time_waiting_on_models_does_not_count_against_the_time_limit(cfg, app_server):
    cfg.budgets.task_timeout_s = 0.0
    llm = FakeLLM({})
    make = llm.session

    def slow_session(*args):
        s = make(*args)
        s.waited_s = 3600.0
        return s

    llm.session = slow_session
    assert Worker(cfg, llm=llm).start(HAPPY).status == FinalStatus.SUCCESS


# --- the agent with a model -----------------------------------------------------------------

def test_full_run_through_the_real_client(keyed, app_server):
    def reply(request):
        system = json.loads(request.content)["messages"][0]["content"]
        if "classify" in system:
            return chat(json.dumps({"intent": "process_invoice", "vendor": "Acme Corp", "invoice_number": None}))
        if "plan a business task" in system:
            return chat(json.dumps(GOOD_PLAN))
        return chat(json.dumps(ACME_SNIPPETS))

    calls = []
    transport = httpx.MockTransport(lambda r: calls.append(r) or reply(r))
    state = Worker(keyed, llm=LLMClient(keyed, transport=transport)).start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert (state.spec.source, state.plan.source, state.facts["extractor"]) == ("llm", "llm", "llm:gemini")
    assert state.usage["llm_calls"] == 3 and len(calls) == 3
    assert app_server.invoices()[0]["amount"] == "4250.00"

    # the same request again, offline: every model reply comes from the cache
    again = Worker(keyed, llm=LLMClient(keyed, offline=True, transport=httpx.MockTransport(reply))).start(HAPPY)
    assert again.status == FinalStatus.SUCCESS and again.usage["llm_calls"] == 0
    assert again.plan.source == "llm"


def test_rejected_plans_are_not_served_from_the_cache(keyed, app_server):
    no_write = plan(("p1", "find_documents", {"query": "Acme Corp"}))  # never calls app_create
    plans = [no_write, no_write, GOOD_PLAN]

    def reply(request):
        system = json.loads(request.content)["messages"][0]["content"]
        if "classify" in system:
            return chat(json.dumps({"intent": "process_invoice", "vendor": "Acme Corp", "invoice_number": None}))
        if "plan a business task" in system:
            return chat(json.dumps(plans.pop(0)))
        return chat(json.dumps(ACME_SNIPPETS))

    first = Worker(keyed, llm=LLMClient(keyed, transport=httpx.MockTransport(reply))).start(HAPPY)
    assert first.status == FinalStatus.SUCCESS and first.plan.source == "template"

    calls = []
    transport = httpx.MockTransport(lambda r: calls.append(r) or reply(r))
    again = Worker(keyed, llm=LLMClient(keyed, transport=transport)).start(HAPPY)
    assert again.status == FinalStatus.SUCCESS and again.plan.source == "llm"
    assert len(calls) == 1 and plans == []  # only the plan was asked again; the rest came from the cache


def test_model_values_not_in_the_request_are_ignored(cfg, app_server):
    llm = FakeLLM({"understand": [{"intent": "process_invoice", "vendor": "Acme Corporation"}]})
    state = Worker(cfg, llm=llm).start(HAPPY)
    assert state.status == FinalStatus.NEEDS_INPUT and state.pending.field == "vendor"
    assert any("'Acme Corporation' is not in the request" in n for n in state.notes)


def test_valid_model_plan_is_used(cfg, app_server):
    state = Worker(cfg, llm=FakeLLM({"plan": [GOOD_PLAN]})).start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert state.plan.source == "llm" and [s.id for s in state.plan.steps] == ["p1", "p2", "p3", "p4"]


def test_invalid_model_plan_gets_a_repair_then_the_template(cfg, app_server):
    sneaky = plan(("p1", "find_documents", {"query": "Acme Corp"}), ("p2", "read_document", {"path": ref("p1.path")}),
                  ("p3", "extract_fields", {"text": ref("p2.text"), "accept_issues": True}),
                  ("p4", "app_create", {"invoice": ref("p3.fields")}))
    llm = FakeLLM({"plan": [sneaky, sneaky]})
    state = Worker(cfg, llm=llm).start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert state.plan.source == "template"
    assert "can only be set by the user" in llm.prompts[1][2]  # the repair turn shows the errors
    assert any("model plan not used" in n for n in state.notes)


def _bad_lookup_plan(prefix, after=None):
    """Passes every plan rule, wrong at runtime: looks a record up by its invoice number as if it were an id."""
    src = after or f"{prefix}0"
    steps = [] if after else [(f"{prefix}0", "find_documents", {"query": "Acme Corp"})]
    return plan(*steps, (f"{prefix}1", "app_get", {"id": ref(f"{src}.invoice_number")}),
                (f"{prefix}2", "read_document", {"path": ref(f"{src}.path")}),
                (f"{prefix}3", "extract_fields", {"text": ref(f"{prefix}2.text")}),
                (f"{prefix}4", "app_create", {"invoice": ref(f"{prefix}3.fields")}))


def test_runtime_argument_error_triggers_a_replan(cfg, app_server):
    fixed = plan(("r1", "read_document", {"path": ref("p0.path")}), ("r2", "extract_fields", {"text": ref("r1.text")}),
                 ("r3", "app_create", {"invoice": ref("r2.fields")}))
    llm = FakeLLM({"plan": [_bad_lookup_plan("p"), fixed]})
    state = Worker(cfg, llm=llm).start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert state.usage["replans"] == 1
    assert [(s.id, s.status) for s in state.plan.steps] == [
        ("p0", "done"), ("p1", "failed"), ("r1", "done"), ("r2", "done"), ("r3", "done")]
    assert "valid integer" in llm.prompts[1][2]


def test_replans_are_bounded(cfg, app_server):
    llm = FakeLLM({"plan": [_bad_lookup_plan("p"), _bad_lookup_plan("q", after="p0"),
                            _bad_lookup_plan("r", after="p0")]})
    state = Worker(cfg, llm=llm).start(HAPPY)
    assert state.status == FinalStatus.FAILED and "unusable arguments" in state.reason
    assert state.usage["replans"] == cfg.budgets.max_replans
    assert app_server.invoices() == []


def test_ungrounded_model_value_is_replaced_by_the_rules_value(cfg, app_server):
    llm = FakeLLM({"extract": [{**ACME_SNIPPETS, "total": "9,999.00"}]})
    state = Worker(cfg, llm=llm).start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert state.facts["extractor"] == "llm:fake" and state.facts["invoice"]["amount"] == "4250.00"
    assert any("'9,999.00' is not in the document" in n for n in state.facts["extraction_notes"])


def test_disagreeing_extractors_ask_the_user(cfg, app_server):
    llm = FakeLLM({"extract": [{**ACME_SNIPPETS, "due_date": "2026-09-28"}]})
    state = Worker(cfg, llm=llm).start(HAPPY)
    assert state.status == FinalStatus.NEEDS_INPUT
    assert "extractors disagree on the due date" in state.pending.question
    assert app_server.invoices() == []


def test_hash_before_the_invoice_number_is_no_disagreement(cfg, app_server):
    # a real reply: the model copied "#GX-2210" from "Statement / Invoice #GX-2210"
    llm = FakeLLM({"extract": [{"vendor": "Globex Ltd", "invoice_number": "#GX-2210", "invoice_date": "Sep 30, 2026",
                                "due_date": "30 Oct 2026", "subtotal": "2,760.50", "tax": "220.00",
                                "total": "$2,980.50", "currency": "$"}]})
    state = Worker(cfg, llm=llm).start("Process the latest Globex Ltd invoice")
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert state.facts["extractor"] == "llm:fake" and app_server.invoices()[0]["invoice_number"] == "GX-2210"


def test_unavailable_models_fall_back_everywhere(cfg, app_server):
    down = [LLMUnavailable("all providers down")]
    state = Worker(cfg, llm=FakeLLM({"understand": down, "plan": down, "extract": down})).start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert (state.spec.source, state.plan.source, state.facts["extractor"]) == ("rules", "template", "rules")
    notes = " ".join(state.notes + state.facts["extraction_notes"])
    assert "understanding" in notes and "model plan not used" in notes and "extraction" in notes


# --- the critic -----------------------------------------------------------------------------

def verdicts(*supported, reason="the document says otherwise"):
    return {"claims": [{"id": i, "supported": ok, "reason": "" if ok else reason}
                       for i, ok in enumerate(supported, 1)]}


@pytest.fixture
def critic_cfg(cfg):
    cfg.llm.critic_enabled = True
    return cfg


def test_critic_uses_its_own_budget_and_prefers_another_provider(keyed):
    keyed.llm.max_critic_calls = 1
    script = Script(groq=[chat('{"answer": 1}')])
    s, state = session(keyed, script)
    assert s.complete_json("critic", "sys", "u", Answer, avoid="gemini")[1] == "groq"  # gemini comes first
    assert (state.usage["critic_calls"], state.usage["llm_calls"]) == (1, 0)
    assert not s.available("critic") and s.available("plan")


def test_critic_agreeing_changes_nothing(critic_cfg, app_server):
    llm = FakeLLM({"extract": [ACME_SNIPPETS], "critic": [verdicts(True, True, True)]})
    state = Worker(critic_cfg, llm=llm).start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert ("critic", "fake") in llm.avoided  # the extractor's provider
    claims = next(user for role, _, user in llm.prompts if role == "critic")
    assert "4,250.00 USD" in claims and "October 28, 2026" in claims and "INV-1057" in claims
    critic = state.facts["critic"]
    assert critic["provider"] == "fake" and [v["supported"] for v in critic["verdicts"]] == [True, True, True]
    assert state.facts["accepted_issues"] == [] and state.usage["critic_calls"] == 1
    assert "## Critic check (fake)" in (critic_cfg.paths.runs_dir / state.task_id / "report.md").read_text(encoding="utf-8")


def test_critic_doubt_asks_the_user_before_writing(critic_cfg, app_server):
    llm = FakeLLM({"critic": [verdicts(False, True, True, reason="total is 4,520.00"),
                              verdicts(False, True, True, reason="total is 4,520.00")]})
    w = Worker(critic_cfg, llm=llm)
    state = w.start(HAPPY)
    assert state.status == FinalStatus.NEEDS_INPUT
    assert "critic doubts the total: total is 4,520.00" in state.pending.question
    assert ("critic", None) in llm.avoided  # rule-based extraction: nothing to avoid
    assert app_server.invoices() == []
    state = w.answer(state.task_id, "1")
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert any("critic doubts the total" in i for i in state.facts["accepted_issues"])


def test_critic_cannot_remove_other_issues(critic_cfg, app_server):
    llm = FakeLLM({"extract": [{**ACME_SNIPPETS, "due_date": "2026-09-28"}], "critic": [verdicts(True, True, True)]})
    state = Worker(critic_cfg, llm=llm).start(HAPPY)
    assert state.status == FinalStatus.NEEDS_INPUT
    assert "extractors disagree on the due date" in state.pending.question


def test_critic_unavailable_or_silent_is_a_note(critic_cfg, app_server):
    state = Worker(critic_cfg, llm=FakeLLM({"critic": [LLMUnavailable("groq: rate limited")]})).start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert any("critic unavailable" in n for n in state.facts["extraction_notes"])
    assert state.facts["critic"] is None

    state = Worker(critic_cfg, llm=FakeLLM({"critic": [{"claims": [{"id": 1, "supported": True}]}]})).start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert "critic gave no verdict on the due date" in state.facts["extraction_notes"]
    assert [v["supported"] for v in state.facts["critic"]["verdicts"]] == [True, None, None]

    state = Worker(critic_cfg, llm=FakeLLM({})).start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert any("no critic model available" in n for n in state.facts["extraction_notes"])


def test_critic_disabled_makes_no_call(cfg, app_server):
    llm = FakeLLM({"critic": [verdicts(False, False, False)]})
    state = Worker(cfg, llm=llm).start(HAPPY)
    assert state.status == FinalStatus.SUCCESS, state.reason
    assert all(role != "critic" for role, _, _ in llm.prompts) and state.facts["critic"] is None
