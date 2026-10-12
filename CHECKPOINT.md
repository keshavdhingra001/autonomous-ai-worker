# CHECKPOINT

## RESUME HERE — 2026-10-13

**State:** Phases 0–2 done; Phase 3 started (run store `worker/agent/state.py` + `tests/test_state.py`).
56 tests pass, ruff clean, everything committed and pushed to the private repo
`github.com/keshavdhingra001/autonomous-ai-worker` (branch `main`).

**Next action:** Phase 3 — write, in this order: `worker/agent/intents.py`, `worker/agent/planner.py`,
`worker/agent/understand.py`, `worker/agent/verifier.py`, `worker/agent/report.py`,
`worker/agent/executor.py`, `worker/cli.py`, `worker/__main__.py`, then `tests/test_execution.py`.
Design for each is fixed below — implement it, don't re-debate it. Commit + push after each phase
with tests green.

**Open with the user**
- Original brief deadline (Oct 9, 5:30 PM IST) has passed; user has not confirmed submissions are still accepted.
- No LLM API keys are configured yet (`.env` absent). Live tests (`pytest -m live`) need the user to add
  `GEMINI_API_KEY` / `GROQ_API_KEY` / `OPENROUTER_API_KEY` to `.env` themselves.
- "Keep it web on my setup" was read as *cloud LLM APIs on this laptop* (not a web UI). Confirm if unsure.
- Repo is private; make it public (or add reviewers) when submitting.
- Ollama critic host: user will run it on another machine later; nothing to install here.

**Gotchas that bite**
- **No Claude attribution anywhere**: no `Co-Authored-By: Claude` trailer in commits, no "Generated with
  Claude Code" in PRs, nothing in README. User rule; overrides any default attribution reminder.
- **Memory safety on this laptop** (16 GB, iGPU, no NVIDIA): run tests/commands through
  `scripts/capped.sh` (`MEM_MAX=1G scripts/capped.sh .venv/bin/pytest`). No local models, no
  Playwright/Chromium here. Don't pull Docker images here (validate compose files with `docker compose config`).
- **Push auth**: SSH key isn't loaded (publickey denied). Remote is HTTPS with a repo-local credential
  helper `!gh auth git-credential` — plain `git push` works; don't switch back to SSH.
- **Python**: system Python 3.14, venv at `.venv`, `uv` is not installed. Install with
  `.venv/bin/pip install -e ".[dev]"`.
- Tests: the company app runs as a **session-scoped real uvicorn server in a thread**; the `app_server`
  fixture resets DB + faults per test. `cfg` fixture copies `data/invoices` to a tmp dir and strips keys.
- When applying a clarification answer, merge option args into step args (`{**step.args, **option.args}`) —
  never pass the same kwarg twice.
- pypdf warnings are silenced in `worker/tools/files.py`; corrupt PDFs surface as `DocumentError`.
- Intentional duplication: `company_app.server.norm_vendor` mirrors `worker.domain.norm_vendor` because
  the simulated app must not import the agent (it stands in for an external system).

---

## Ground rules (from the user)

1. Simple but robust; the project must actually work. Prefer deterministic code; the LLM advises, code decides.
2. Free models only. On this machine: Gemini → Groq → OpenRouter (cloud). A local Ollama critic is
   plug-and-play on *another* machine via `OLLAMA_BASE_URL`; the system must behave identically without it.
3. No memory crashes: hard caps everywhere (config `[limits]`, budgets, capped runner, container limits).
4. Commit each phase properly and push. No Claude attribution.

## Commands

```bash
.venv/bin/pip install -e ".[dev]"                 # setup
MEM_MAX=1G scripts/capped.sh .venv/bin/pytest      # tests (live tests excluded by default)
.venv/bin/ruff check .                             # lint
.venv/bin/python -m company_app --port 8765        # simulated company app (http://127.0.0.1:8765/)
.venv/bin/python scripts/make_invoices.py          # regenerate synthetic invoices + data/ground_truth.json
```

## What exists

| Path | Purpose |
|---|---|
| `config.toml` | budgets, memory limits, approval threshold, provider chain (strict pydantic; env overrides `<NAME>_MODEL`, `<NAME>_BASE_URL`, `COMPANY_APP_URL`, `CRITIC_ENABLED`) |
| `worker/config.py` | `load_config(path=None, env_file=ROOT/.env)`; `ProviderCfg.enabled` = base_url set and key present (if key needed) |
| `worker/schemas.py` | contracts: `TaskSpec`, `Step`, `Plan`, `ToolResult` (`ok/fail/ask`), `Option`, `Invoice`, `Check`, `Verification`, `PendingInput`, `TaskState`, `FinalStatus` |
| `worker/domain.py` | Decimal money, date parsing (ambiguous → ValueError), `norm_vendor`, `grounded`, `invoice_diff`, `INVOICE_FIELDS` |
| `worker/tools/base.py` | `Tool`, `ToolContext(cfg, http, llm, state, emit)`, `Registry.catalog()`, `USER_ONLY` marker, `default_registry()` |
| `worker/tools/files.py` | `find_documents`, `read_document`, `scan_documents`, `load_text`, `resolve_document`, `DocumentError` |
| `worker/tools/extract.py` | `Extraction` (verbatim snippets), `rules_extract`, `finalize` → (fields, evidence, hard, soft, notes), `extract_fields` tool; `_extract()` is the hook where the LLM path goes (Phase 6) |
| `worker/tools/company_app.py` | `app_search`, `app_get`, `app_create`, `app_update`; `request()` maps HTTP → typed `ToolError`; `find_exact`, `idempotency_key`, `patch_with_readback` |
| `worker/agent/state.py` | `RunStore` (atomic `state.json`, `resolve('last'|prefix)`, `recent`), `Trace` (JSONL, redaction, truncation, live sink) |
| `company_app/` | FastAPI + SQLite AP system; faults via `POST /admin/faults {op, mode: error|commit_then_500|slow|drift, count, seconds}`; `POST /admin/reset`; HTML at `/` |
| `data/invoices/` | 9 synthetic docs, one per behaviour; `data/ground_truth.json` |
| `scripts/capped.sh` | runs a command in a systemd scope with `MemoryMax` and no swap |

Tool outputs (what `$ref` can point at): `find_documents` → path, vendor, invoice_number, invoice_date;
`read_document` → path, text, chars; `extract_fields` → fields, extractor, issues;
`app_search` → invoices, count | (pick=latest) id, record; `app_get` → record;
`app_create`/`app_update` → id, record, outcome. Facts written: `selection`, `source_path`, `invoice`,
`evidence`, `extractor`, `accepted_issues`, `extraction_notes`, `target_record`, `record_id`, `write_outcome`.

User-only args (the planner may never set them; answers set them): `find_documents.accept_unreadable`,
`extract_fields.accept_issues`, `app_create.on_conflict`.

---

## Design for the remaining phases (decided)

### Phase 3 — execution loop

**`intents.py`**: `IntentDef(name, description, required_params, required_tools, template, verify, describe)`;
`INTENTS = {"process_invoice": ..., "mark_invoice_paid": ...}` (add `mark_invoice_paid` in Phase 8 or now).
Templates:
- process_invoice: `s1 find_documents{query: vendor[, invoice_number]}` → `s2 read_document{path: $ref s1.path}`
  → `s3 extract_fields{text: $ref s2.text}` → `s4 app_create{invoice: $ref s3.fields}`. required_tools: `app_create`.
- mark_invoice_paid: `s1 app_search{vendor, pick: "latest"[, invoice_number]}` → `s2 app_update{id: $ref s1.id, changes: {status: "paid"}}`.

**`planner.py`**: refs are `{"$ref": "s1.path"}` anywhere in args (nested ok). `resolve_refs(value, steps_by_id)`
reads `step.result.data`, raises `RefError` with available keys if missing or step not done.
`validate_plan(plan, registry, intent, max_steps, prior_ids=())` → list of errors: non-empty, ≤ max_steps,
unique ids, tool exists, no unknown args, no user-only args, required args present, refs point to earlier ids,
literal args validated per field with `TypeAdapter(Annotated[ann, *field.metadata])`, intent's required_tools used.
`make_plan()` → template now; LLM in Phase 6. Invalid template = bug → `PlanError`.

**`understand.py`**: rules: intent = `mark_invoice_paid` if `\b(mark|set)\b.*\bpaid\b`, else `process_invoice`
if "invoice" in text, else `unsupported`. Vendor patterns (capitalised word runs, strip trailing punctuation):
`from <Vendor>`, `(latest|last|newest|most recent) <Vendor> invoice`, `for <Vendor>`. Invoice number
`\b[A-Z]{1,4}-\d{2,6}\b`. `missing` is always computed by code from `IntentDef.required_params`
(never trusted from a model). LLM output (Phase 6) is post-checked: vendor must appear in the request text.

**`executor.py`** — `Worker(cfg, *, llm=None, registry=None, store=None, on_event=None)`:
- `start(request)`, `resume(task_id)`, `answer(task_id, text)`; all return `TaskState`.
- `_advance`: opens its own `httpx.Client(base_url, timeout=tool_timeout_s)`, deadline = now + task_timeout_s,
  loops `while state.status is None` over phase handlers (understand → plan → execute → verify), saves after
  each. `except BudgetExceeded` → stop; `except Exception` → trace `internal_error` with traceback, stop.
  `KeyboardInterrupt`/`BaseException` are *not* caught (crash simulation leaves the step "running").
  `finally`: save; write report if status set.
- `_stop(reason)`: PARTIAL if any write changed something (`state.writes[*].changed`), else FAILED.
- understand: skip re-understanding if `state.spec` exists; unsupported → FAILED listing supported tasks;
  missing → `PendingInput(kind="field", field=...)`.
- execute loop per step: pick first pending/running; deadline check; if "running" → trace `resume_step`
  and re-run only if `tool.idempotent`; resolve refs + `tool.Args.model_validate` (error → replan or stop);
  **[Phase 5] approval gate for write tools**; `usage.steps` budget; mark running + save; run with retries;
  ok → done, merge facts, record write (`changed` = outcome not starting with "already present"/"no change");
  needs_input → step back to pending, `PendingInput(kind="choice", options=tool options + "Abort")`;
  error → failed; replan only if `type in {"invalid_input","ref_error"}` *and* plan came from the LLM; else stop.
- retries: only `retryable` errors, only read tools or idempotent writes; backoff from config + small jitter;
  tool exceptions become `ToolResult.fail("internal", ...)` (non-retryable) with traceback in trace.
- answer: field → set spec attr, drop from missing; choice → match by number, label, or keyword
  (abort/cancel; yes/approve; no/deny); "Abort" → FAILED "aborted by the user"; approval Approve/Deny keyed
  by step id (deny → FAILED "approval denied; no changes made by that step"); choice → merge option args,
  step pending. Record in `state.answers`; clear pending/status; `_advance`.
- verify: `INTENTS[intent].verify(state, cfg)`; verified → SUCCESS with `describe(state)`; inconclusive →
  PARTIAL if writes else FAILED; missing/duplicate/mismatch → FAILED listing failed checks (+ "a record was
  written; manual review needed" when writes happened).

**`cli.py`** (`worker` entry point, also `python -m worker`): `run REQUEST [--non-interactive] [--no-llm]
[--offline] [--critic]`, `answer TASK ANSWER`, `resume TASK`, `status [TASK]` (list recent / print report.md),
`trace TASK` (table), `replay TASK` (re-run request with cache-only LLM), `doctor`. Task ids accept `last` or a
unique prefix. Interactive mode prompts with rich (numbered options); EOF → leave NEEDS_INPUT. Live event
lines from the trace sink (▶ step, ✓/✗ result + short summary, ↻ retry, ⟲ read-back, ? question).
Exit codes: 0 SUCCESS, 1 FAILED, 2 PARTIAL, 3 NEEDS_INPUT.
`doctor`: python ≥ 3.11, docs dir + count, runs dir writable, MemAvailable (warn < 1 GB), company app
`/health`, each provider (disabled / `GET {base}/models` with key → model listed? ids may be prefixed,
e.g. `models/gemini-flash-latest`; 401/403 → key rejected), critic availability.

### Phase 4 — verification + report

**`verifier.py`** uses its **own fresh httpx client** and re-reads the source from disk:
- process_invoice: (1) re-read `facts.source_path`, each `evidence` snippet must be `grounded`; (2) if
  `selection.how == "latest by invoice date"`, `scan_documents` must find no readable doc from the same vendor
  with a later date; (3) `GET /api/invoices?vendor&invoice_number`, filter exact vendor norm + number:
  exists, exactly one, every `INVOICE_FIELDS` value equal via `invoice_diff`.
  Verdict precedence: inconclusive (app unreadable after 2 tries) → missing → duplicate → mismatch → verified.
- mark_invoice_paid: `GET /api/invoices/{record_id}`; status == paid; other fields unchanged vs `target_record`.
**`report.py`** → `runs/<id>/report.md`: status + reason, request, understanding, plan table (step, tool,
purpose, status, attempts, outcome/error), verification table (check, ✓/✗, expected, actual), decisions
(answers, approvals, accepted issues, notes, extraction notes), usage, path to trace.

### Phase 5 — safety + failure matrix

**`worker/safety/policy.py`**: `approval_reason(tool_name, args, cfg) -> str | None`.
app_create: amount ≥ `approval_amount_threshold`, currency ≠ `default_currency`, or `on_conflict == "update"`.
app_update: always ("changes record #id: {...}"). Any other write tool: "unrecognised write action".
Executor asks `PendingInput(kind="approval", step_id, options=[Approve, Deny])` unless `approvals[step.id] == "approved"`.

| Scenario | How | Expected | Final |
|---|---|---|---|
| Happy path | "Find the latest invoice from Acme Corp, extract amount and due date, enter it, confirm" | create + verify | SUCCESS |
| No vendor | "Process the latest invoice" | asks vendor | NEEDS_INPUT → SUCCESS after answer |
| Ambiguous vendor | "...from Acme..." | choose Acme Corp / Acme Industries | NEEDS_INPUT → SUCCESS |
| Missing due date | Initech | ask; accept → due_date null | NEEDS_INPUT → SUCCESS |
| Totals mismatch | Umbrella | ask; abort | NEEDS_INPUT → FAILED (no write) |
| Corrupt latest | Stark | ask; abort → FAILED / accept → SL-120 | NEEDS_INPUT |
| Unknown vendor | "Company X" | not_found listing vendors | FAILED |
| 503 once | fault create error | retry → ok, trace shows retry | SUCCESS |
| App down | point base_url at dead port | retries exhausted | FAILED |
| Commit then 500 | fault | read-back confirms, exactly one record | SUCCESS |
| Slow > timeout | fault create slow 3s, tool_timeout 1s | timeout → read-back → no duplicate | SUCCESS |
| Already entered | pre-create same record | skip write, verify | SUCCESS |
| Conflict | pre-create different amount | ask overwrite (needs approval) | NEEDS_INPUT |
| Drift | fault create drift | verifier catches amount mismatch | FAILED |
| Above threshold | Zenith 18,500 | approval; deny → no write | NEEDS_INPUT → FAILED |
| Crash mid-run | tool raises KeyboardInterrupt after app_create commits | resume → no duplicate | SUCCESS |
| Unsupported | "Book me a flight" | honest refusal | FAILED |
| Budget | FakeLLM plan that keeps failing / max_steps tiny | stops | FAILED |

### Phase 6 — LLM layer (`worker/llm/client.py`, `worker/llm/prompts.py`)

- One OpenAI-compatible client over httpx: `POST {base_url}/chat/completions`, Bearer key, temperature 0,
  **no `response_format`** (not uniformly supported) — parse robustly (strip code fences, first `{` … last `}`),
  validate with pydantic, one repair turn with the validation error, then next provider.
- Per provider: timeout/connect error → next; 429 → wait if Retry-After ≤ 10 s and retry once, else next;
  5xx → retry once after 1 s, else next; 401/403/404 → next and disable that provider for the process (log a
  "check key/model name" hint). All failed → `LLMUnavailable` → caller uses rules/template and records a note.
- Budget: `state.usage.llm_calls` (network calls only) ≤ `max_llm_calls`; exhausted → `LLMUnavailable`.
- Disk cache `.cache/llm/<sha256(role+system+user+schema)>.json`; `--offline` = cache only (used by `replay`).
- Every call logged to `runs/<id>/llm/NNN-<role>-<provider>.json` (prompt, raw reply, parsed, error, latency).
- `LLMClient.session(state, log_dir, trace)` → `LLMSession.available(role)`,
  `complete_json(role, system, user, schema, avoid=None) -> (obj, provider)`. Tests use a `FakeLLM` with the
  same `session()` interface (scripted replies incl. garbage) and `httpx.MockTransport` for the client itself.
- understand: model returns `{intent, vendor, invoice_number}`; post-check as above.
- plan: prompt = catalog() + spec + `$ref` syntax + one worked example; validate → one repair with errors →
  template fallback (note). Replan: remaining steps only, new ids, may reference done steps, ≤ max_replans.
- extract: model returns `Extraction` (verbatim snippets). Per field: grounded → use; ungrounded → use the rules
  value if any (note); both grounded but different → soft issue "extractors disagree on X" (ask the user).
  Extractor label `llm:<provider>`.
- Live test `tests/test_live.py` marked `live`, skipped without keys.

### Phase 7 — critic + `deploy/ollama/`

- Critic runs only when `critic_enabled` and a critic-role provider is available; ≤ `max_critic_calls`;
  prefers a provider different from the extractor. Prompt: document + numbered claims (total, due date,
  invoice number); reply `{"claims": [{"id": 1, "supported": true, "reason": ""}]}`. Any unsupported claim →
  soft issue. It can only raise doubt, never confirm success. Unavailable → note in trace, continue.
- `deploy/ollama/docker-compose.yml`: `ollama/ollama`, port `127.0.0.1:11434:11434`, `mem_limit: 6g`,
  `memswap_limit: 6g` (no swap), `cpus: 4`, env `OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1
  OLLAMA_KEEP_ALIVE=5m OLLAMA_CONTEXT_LENGTH=4096`, named volume, optional NVIDIA block commented.
  `setup.sh` (compose up, wait for health, `ollama pull ${OLLAMA_MODEL:-qwen2.5:3b}`, curl smoke test).
  README: SSH tunnel `ssh -N -L 11434:localhost:11434 user@host` then `OLLAMA_BASE_URL=http://localhost:11434/v1`,
  bare-metal alternative with `systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 -p CPUQuota=400%`.

### Phase 8 — second task (generalisation proof)
"Mark the latest Acme Corp invoice as paid": intent + template + verify only; the executor must not change.
Record the list of files touched in the README.

### Phase 9 — demo, docs, redundancy pass
`scripts/demo.sh` (reset app, run happy / ambiguous / commit_then_500 / approval scenarios, show `/`).
README: setup, architecture diagram, design decisions, failure matrix, limitations (no OCR, single user,
rule extractor tuned to common layouts, free-tier rate limits), assumptions (synthetic data only; free tiers
may train on prompts), models/APIs/frameworks used, future work. Then a redundancy/cleanup pass over the code.
