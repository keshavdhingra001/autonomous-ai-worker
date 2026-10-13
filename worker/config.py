"""Configuration: config.toml holds non-secret settings, the environment (or .env) holds keys and overrides.

Every section is a strict pydantic model, so a typo in config.toml fails at startup with a clear
message instead of surfacing later as an odd runtime error.
"""

from __future__ import annotations

import os
import tomllib
from decimal import Decimal
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, SecretStr

ROOT = Path(__file__).resolve().parent.parent


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AppCfg(_Strict):
    base_url: str
    db_path: Path


class PathsCfg(_Strict):
    documents_dir: Path
    runs_dir: Path
    llm_cache_dir: Path


class BudgetsCfg(_Strict):
    max_steps: int
    max_replans: int
    max_retries: int
    retry_backoff_s: list[float]
    tool_timeout_s: float
    task_timeout_s: float
    max_llm_calls: int
    llm_timeout_s: float


class LimitsCfg(_Strict):
    max_document_bytes: int
    max_pdf_pages: int
    max_text_chars: int
    max_files_scanned: int


class SafetyCfg(_Strict):
    approval_amount_threshold: Decimal
    default_currency: str


class ProviderCfg(_Strict):
    name: str
    base_url: str
    model: str
    roles: list[str]
    api_key_env: str | None = None
    timeout_s: float | None = None
    local: bool = False         # a model server you run yourself (Ollama, LM Studio): its key is optional
    api_key: SecretStr | None = None

    @property
    def enabled(self) -> bool:
        if not self.base_url:
            return False
        return self.local or self.api_key_env is None or self.api_key is not None


class LLMCfg(_Strict):
    critic_enabled: bool
    max_critic_calls: int
    prefer: Literal["cloud", "local"]
    planner: Literal["auto", "local", "cloud", "template"] = "auto"
    providers: list[ProviderCfg]


class Config(_Strict):
    app: AppCfg
    paths: PathsCfg
    budgets: BudgetsCfg
    limits: LimitsCfg
    safety: SafetyCfg
    llm: LLMCfg


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def load_config(path: Path | None = None, env_file: Path | None = ROOT / ".env") -> Config:
    """Load config.toml, apply environment overrides, and resolve relative paths against the repo root."""
    if env_file is not None and env_file.exists():
        load_dotenv(env_file, override=False)
    with open(path or ROOT / "config.toml", "rb") as fh:
        cfg = Config.model_validate(tomllib.load(fh))

    cfg.app.base_url = os.environ.get("COMPANY_APP_URL", cfg.app.base_url).rstrip("/")
    cfg.app.db_path = _abs(cfg.app.db_path)
    for name in ("documents_dir", "runs_dir", "llm_cache_dir"):
        setattr(cfg.paths, name, _abs(getattr(cfg.paths, name)))

    if "CRITIC_ENABLED" in os.environ:
        cfg.llm.critic_enabled = _truthy(os.environ["CRITIC_ENABLED"])
    prefer = os.environ.get("LLM_PREFER", "").strip().lower()
    if prefer:
        if prefer not in ("cloud", "local"):
            raise ValueError(f"LLM_PREFER must be 'cloud' or 'local', not {os.environ['LLM_PREFER']!r}")
        cfg.llm.prefer = prefer
    planner = os.environ.get("LLM_PLANNER", "").strip().lower()
    if planner:
        if planner not in ("auto", "local", "cloud", "template"):
            raise ValueError("LLM_PLANNER must be 'auto', 'local', 'cloud' or 'template', "
                             f"not {os.environ['LLM_PLANNER']!r}")
        cfg.llm.planner = planner
    for p in cfg.llm.providers:
        prefix = p.name.upper()
        p.base_url = os.environ.get(f"{prefix}_BASE_URL", p.base_url).rstrip("/")
        p.model = os.environ.get(f"{prefix}_MODEL", p.model)
        key = os.environ.get(p.api_key_env, "").strip() if p.api_key_env else ""
        p.api_key = SecretStr(key) if key else None
    return cfg


def _abs(p: Path) -> Path:
    return p if p.is_absolute() else ROOT / p
