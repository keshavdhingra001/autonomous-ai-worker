"""Real model providers. Skipped unless .env (or the shell) sets at least one key or local server URL.

    MEM_MAX=1G scripts/capped.sh .venv/bin/pytest -m live
    LLM_PREFER=local pytest -m live      # local model server first, cloud as backup
    LLM_PLANNER=cloud pytest -m live     # who writes plans (auto, local, cloud, template)
"""

import os

import pytest
from dotenv import dotenv_values
from pydantic import SecretStr

from tests.conftest import ACME_1057
from worker.agent.executor import Worker
from worker.config import ROOT
from worker.llm.client import LLMClient
from worker.schemas import FinalStatus

# Read at import: the autouse fixture in conftest clears these from the environment of every test.
ENV = {k: v for k, v in dotenv_values(ROOT / ".env").items() if v} if (ROOT / ".env").exists() else {}
ENV.update({k: v for k, v in os.environ.items() if v and k.endswith(("_API_KEY", "_BASE_URL", "_MODEL", "PREFER", "PLANNER"))})
SOURCES = ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "OLLAMA_BASE_URL", "LMSTUDIO_BASE_URL")
CRITICS = ("GROQ_API_KEY", "GEMINI_API_KEY", "OLLAMA_BASE_URL", "LMSTUDIO_BASE_URL")

pytestmark = [pytest.mark.live,
              pytest.mark.skipif(not any(ENV.get(k) for k in SOURCES), reason="no model provider in .env")]


@pytest.fixture
def live_cfg(cfg):
    for p in cfg.llm.providers:
        key = ENV.get(p.api_key_env or "")
        p.api_key = SecretStr(key) if key else None
        p.model = ENV.get(f"{p.name.upper()}_MODEL", p.model)
        p.base_url = ENV.get(f"{p.name.upper()}_BASE_URL", p.base_url).rstrip("/")
    cfg.llm.prefer = ENV.get("LLM_PREFER", cfg.llm.prefer).strip().lower()
    cfg.llm.planner = ENV.get("LLM_PLANNER", cfg.llm.planner).strip().lower()
    return cfg


@pytest.mark.parametrize("request_, number", [
    ("Find the latest invoice from Acme Corp, extract amount and due date, enter it, confirm", "INV-1057"),
    ("Please book the newest Globex Ltd bill into accounts payable", "GX-2210"),
])
def test_live_run(live_cfg, app_server, request_, number):
    state = Worker(live_cfg, llm=LLMClient(live_cfg)).start(request_)
    assert state.status == FinalStatus.SUCCESS, f"{state.reason}\nnotes: {state.notes}"
    assert state.spec.source == "llm", state.notes
    assert app_server.invoices()[0]["invoice_number"] == number
    assert state.usage["llm_calls"] <= live_cfg.budgets.max_llm_calls


@pytest.mark.skipif(not any(ENV.get(k) for k in CRITICS), reason="no critic provider in .env")
def test_live_critic_supports_correct_values(live_cfg, app_server):
    live_cfg.llm.critic_enabled = True
    state = Worker(live_cfg, llm=LLMClient(live_cfg)).start(
        "Find the latest invoice from Acme Corp, extract amount and due date, enter it, confirm")
    assert state.status == FinalStatus.SUCCESS, f"{state.reason}\nnotes: {state.notes}"
    critic = state.facts["critic"]
    assert critic and all(v["supported"] for v in critic["verdicts"]), critic


def test_live_mark_paid(live_cfg, app_server):
    record = app_server.create(**ACME_1057).json()
    w = Worker(live_cfg, llm=LLMClient(live_cfg))
    state = w.start("Mark the latest Acme Corp invoice as paid")
    assert state.status == FinalStatus.NEEDS_INPUT and state.pending.kind == "approval", state.reason
    assert state.spec.intent == "mark_invoice_paid" and state.spec.source == "llm", state.notes
    state = w.answer(state.task_id, "approve")
    assert state.status == FinalStatus.SUCCESS, f"{state.reason}\nnotes: {state.notes}"
    stored = app_server.invoices()[0]
    assert (stored["id"], stored["status"]) == (record["id"], "paid")


@pytest.mark.skipif(not any(ENV.get(k) for k in ("OLLAMA_BASE_URL", "LMSTUDIO_BASE_URL")),
                    reason="no local model server in .env")
def test_live_local_only_without_cloud_keys(live_cfg, app_server):
    """The offline setup: no cloud key at all, so the local model understands, plans and extracts."""
    for p in live_cfg.llm.providers:
        if not p.local:
            p.api_key = None
    state = Worker(live_cfg, llm=LLMClient(live_cfg)).start(
        "Find the latest invoice from Acme Corp, extract amount and due date, enter it, confirm")
    assert state.status == FinalStatus.SUCCESS, f"{state.reason}\nnotes: {state.notes}"
    local = {p.name for p in live_cfg.llm.providers if p.local}
    called = [f.stem.rsplit("-", 1)[1] for f in (live_cfg.paths.runs_dir / state.task_id / "llm").glob("*.json")]
    assert called and set(called) <= local, called  # no cloud provider was contacted
    assert "plan" in " ".join(f.name for f in (live_cfg.paths.runs_dir / state.task_id / "llm").glob("*.json"))
