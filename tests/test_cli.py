"""`worker doctor`: how it reports cloud and local model providers (HTTP mocked)."""

import os
import subprocess
import sys

import httpx
from pydantic import SecretStr

from tests.conftest import ENV_VARS
from worker import cli
from worker.config import ROOT


def provider(cfg, name, **changes):
    p = next(p for p in cfg.llm.providers if p.name == name)
    for key, value in changes.items():
        setattr(p, key, value)
    return p


def fake_get(status=200, ids=(), exc=None):
    def get(url, headers=None, timeout=None):
        if exc is not None:
            raise exc
        return httpx.Response(status, json={"data": [{"id": i} for i in ids]})
    return get


def test_local_server_needs_no_key(cfg, monkeypatch):
    p = provider(cfg, "lmstudio", base_url="http://localhost:1234/v1")
    monkeypatch.setattr(cli.httpx, "get", fake_get(ids=["qwen2.5-3b-instruct"]))
    assert cli._check_provider(p) == ("ok", "qwen2.5-3b-instruct available (understand, plan, extract, critic)")


def test_local_server_down_or_without_the_model(cfg, monkeypatch):
    p = provider(cfg, "ollama", base_url="http://localhost:11434/v1")
    monkeypatch.setattr(cli.httpx, "get", fake_get(exc=httpx.ConnectError("refused")))
    level, detail = cli._check_provider(p)
    assert level == "fail" and "is the server running" in detail
    monkeypatch.setattr(cli.httpx, "get", fake_get(ids=["llama3.2:3b"]))
    assert cli._check_provider(p) == ("warn", "model 'qwen2.5:3b' not listed: llama3.2:3b; check OLLAMA_MODEL")


def test_local_server_that_wants_a_key(cfg, monkeypatch):
    p = provider(cfg, "lmstudio", base_url="http://localhost:1234/v1")
    monkeypatch.setattr(cli.httpx, "get", fake_get(status=401))
    assert cli._check_provider(p) == ("fail", "the server wants a key (HTTP 401); set LMSTUDIO_API_KEY in .env")


def test_cloud_provider_without_a_key_is_off(cfg):
    assert cli._check_provider(provider(cfg, "gemini")) == ("off", "no GEMINI_API_KEY in .env")


def test_doctor_shows_the_order_providers_are_asked_in(cfg, monkeypatch, capsys):
    provider(cfg, "groq", api_key=SecretStr("k"))
    provider(cfg, "ollama", base_url="http://localhost:11434/v1")
    cfg.llm.prefer = "local"
    monkeypatch.setattr(cli.httpx, "get", fake_get(ids=["openai/gpt-oss-120b", "qwen2.5:3b"]))
    assert cli.cmd_doctor(None, cfg) == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "local first: ollama → groq (LLM_PREFER=cloud to flip)" in out
    assert "planner built-in templates (local models come first" in out
    assert "no model available" not in out  # once said so when every provider also served the critic


def test_doctor_with_one_group_says_only(cfg, monkeypatch, capsys):
    provider(cfg, "ollama", base_url="http://localhost:11434/v1")
    monkeypatch.setattr(cli.httpx, "get", fake_get(ids=["qwen2.5:3b"]))
    cli.cmd_doctor(None, cfg)
    out = " ".join(capsys.readouterr().out.split())
    assert "local only: ollama" in out and "planner local model, works offline: ollama" in out


def test_doctor_without_any_model(cfg, monkeypatch, capsys):
    monkeypatch.setattr(cli.httpx, "get", fake_get())
    assert cli.cmd_doctor(None, cfg) == 0
    assert "no model available" in " ".join(capsys.readouterr().out.split())


def test_output_survives_a_console_that_cannot_show_symbols(app_server):
    """Windows consoles and redirects often use cp1252, which has no ✓; that once crashed the CLI."""
    env = {**os.environ, **dict.fromkeys(ENV_VARS, ""), "COMPANY_APP_URL": app_server.url, "PYTHONIOENCODING": "cp1252"}
    r = subprocess.run([sys.executable, "-m", "worker", "doctor"], cwd=ROOT, env=env, capture_output=True, timeout=60)
    out, err = r.stdout.decode("cp1252", "replace"), r.stderr.decode("cp1252", "replace")
    assert r.returncode == 0 and "Traceback" not in err, err
    assert "company app" in out and "?" in out
