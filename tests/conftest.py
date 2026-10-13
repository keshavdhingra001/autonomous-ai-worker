"""Shared fixtures. The company app runs as a real HTTP server in a background thread, so the
agent's tools exercise the same network code paths (timeouts, status codes) as in production."""

from __future__ import annotations

import shutil
import socket
import threading
import time

import httpx
import pytest
import uvicorn

from company_app.server import create_app
from worker.config import ROOT, load_config

PROVIDERS = ("GEMINI", "GROQ", "OPENROUTER", "OLLAMA", "LMSTUDIO")
ENV_VARS = (
    "GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "LMSTUDIO_API_KEY",
    *(f"{p}_{suffix}" for p in PROVIDERS for suffix in ("BASE_URL", "MODEL")),
    "CRITIC_ENABLED", "LLM_PREFER", "LLM_PLANNER", "COMPANY_APP_URL",
)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    """Tests never see real keys: no network LLM calls unless a test injects a client."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


class AppServer:
    def __init__(self, db_path):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        config = uvicorn.Config(create_app(db_path), host="127.0.0.1", port=self.port,
                                log_level="error", lifespan="off")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def start(self) -> None:
        self.thread.start()
        deadline = time.monotonic() + 10
        while not self.server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("company app did not start")
            time.sleep(0.02)

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5)

    def reset(self) -> None:
        httpx.post(f"{self.url}/admin/reset").raise_for_status()

    def fault(self, op: str, mode: str, count: int = 1, seconds: float = 0.0) -> None:
        httpx.post(f"{self.url}/admin/faults",
                   json={"op": op, "mode": mode, "count": count, "seconds": seconds}).raise_for_status()

    def create(self, **invoice) -> httpx.Response:
        return httpx.post(f"{self.url}/api/invoices", json=invoice)

    def invoices(self, **params) -> list[dict]:
        return httpx.get(f"{self.url}/api/invoices", params=params).json()["invoices"]


@pytest.fixture(scope="session")
def _server(tmp_path_factory):
    server = AppServer(tmp_path_factory.mktemp("app") / "company.db")
    server.start()
    yield server
    server.stop()


@pytest.fixture
def app_server(_server):
    _server.reset()
    yield _server
    _server.reset()


@pytest.fixture
def cfg(tmp_path, app_server):
    c = load_config(env_file=None)
    c.app.base_url = app_server.url
    docs = tmp_path / "docs"
    shutil.copytree(ROOT / "data" / "invoices", docs)
    c.paths.documents_dir = docs
    c.paths.runs_dir = tmp_path / "runs"
    c.paths.llm_cache_dir = tmp_path / "llm-cache"
    c.budgets.retry_backoff_s = [0.01, 0.02, 0.04]
    c.budgets.tool_timeout_s = 2.0
    for p in c.llm.providers:
        p.api_key = None
    return c


ACME_1057 = {
    "vendor": "Acme Corp", "invoice_number": "INV-1057", "amount": "4250.00", "currency": "USD",
    "invoice_date": "2026-09-28", "due_date": "2026-10-28",
}
