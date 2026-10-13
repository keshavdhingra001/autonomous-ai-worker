# Autonomous AI Worker

Give it a business task in plain language, for example

> Find the latest invoice from Acme Corp, extract amount and due date, enter it, confirm

and it works out what is being asked, plans the steps, carries them out with real tool calls
(documents on disk, a company application over HTTP), recovers from the failures it can recover
from, asks a person when it cannot decide safely, and then checks the outcome independently before
it reports `SUCCESS`, `PARTIAL`, `FAILED` or `NEEDS_INPUT`.

The rule throughout: **deterministic code decides, the model advises.** A model may read the
request, write the plan and locate invoice fields, but every value it returns is checked against
its source, every plan is validated before it runs, and every model role has a rule-based fallback.
With no API keys at all the worker still runs end to end.

## Setup

Runs on Windows, macOS and Linux with Python 3.11 or newer. Nothing else is required: with no
API keys and no local model the worker runs on its rule-based fallbacks. Keys and local models
make it better at loosely worded requests and unusual invoice layouts.

### 1. Install

You need Python 3.11+ (on Windows, the installer from https://www.python.org/downloads/, which
includes the `py` launcher) and Git (https://git-scm.com). If `git clone` asks you to sign in,
`gh auth login` from the GitHub CLI is the easiest way.

Windows (PowerShell):

```powershell
git clone https://github.com/keshavdhingra001/autonomous-ai-worker.git
cd autonomous-ai-worker
py -m venv .venv                  # or: python -m venv .venv
.venv\Scripts\Activate.ps1        # cmd.exe: .venv\Scripts\activate.bat
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

If PowerShell refuses to run `Activate.ps1`, allow local scripts once with
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

macOS and Linux:

```bash
git clone https://github.com/keshavdhingra001/autonomous-ai-worker.git
cd autonomous-ai-worker
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
cp .env.example .env
```

Every later command assumes the virtual environment is active (the prompt shows `(.venv)`).

### 2. Add model providers (optional)

Open `.env` in any editor (`notepad .env` on Windows) and fill in what you have. Each one is
optional, and the worker uses whatever is set up on that machine.

| Provider | Get it | `.env` line |
|---|---|---|
| Groq (free tier) | https://console.groq.com/keys | `GROQ_API_KEY=...` |
| Google Gemini (free tier) | https://aistudio.google.com/apikey | `GEMINI_API_KEY=...` |
| OpenRouter (`:free` models) | https://openrouter.ai/keys | `OPENROUTER_API_KEY=...` |
| Ollama on this or another machine | [Local models](#local-models) | `OLLAMA_BASE_URL=http://localhost:11434/v1` |
| LM Studio on this machine | [Local models](#local-models) | `LMSTUDIO_BASE_URL=http://localhost:1234/v1` |

Free models come and go. If `worker doctor` says a model is not listed, pick another one (for
OpenRouter, any id ending in `:free` on https://openrouter.ai/models) and set it with `<NAME>_MODEL`,
e.g. `OPENROUTER_MODEL=...`.

When both cloud and local providers are set up, `LLM_PREFER` decides which group is asked first:
`cloud` (the default) uses the local model when a free tier runs out for the day; `local` uses the
cloud as a backup when the local model is off or fails. A provider that answers "rate limited" is
skipped for as long as it asks (a minute if it does not say), one that cannot be reached for 30 s.

`LLM_PLANNER` decides who writes the plan, the slowest model job on a CPU. `worker doctor` shows
the result in its `planner` line.

| Set up | `LLM_PLANNER=auto` (the default) |
|---|---|
| local models only | the local model plans, so everything works offline |
| cloud only, or both with `LLM_PREFER=cloud` | the cloud model plans; a local model never does |
| both with `LLM_PREFER=local` | the built-in template plans: no slow local planning call |
| no models | the built-in template plans |

`LLM_PLANNER=cloud` lets the cloud plan even with `LLM_PREFER=local` (the plan prompt holds the
request and the tool list, never the invoice), `local` makes the local model plan, and `template`
never asks a model. Whoever plans, the plan is validated before it runs, and when no valid plan
comes back the template is used.

### 3. Run

```bash
python -m company_app       # window 1: the simulated company app, http://127.0.0.1:8765/
worker doctor               # window 2: checks the app, documents, providers and their order
worker run "Find the latest invoice from Acme Corp, extract amount and due date, enter it, confirm"
```

Or use the web page instead of the terminal (in window 2):

```bash
worker serve                # then open http://127.0.0.1:8800/
```

It starts tasks, shows their progress, puts questions and approvals on buttons, and shows each
task's report and full trace. It uses the same tasks as the command line, so `worker status` and
`worker answer` see what the page started and the other way round. It only listens on this
computer: whoever can open it can approve writes to the company app.

`worker doctor` prints a line per provider: ✓ ready, ✗ configured but not working (with the
reason), – not set up, and the order providers are asked in.

In PowerShell, put a request that contains `$` in single quotes: inside double quotes PowerShell
reads `$4250` as a variable.

`python scripts/demo.py` starts its own app instance (port 8799, `var/demo.db`), resets it, and
walks through five scenarios: the happy path, an ambiguous vendor, a write that fails after it was
saved, an approval, and the second task type. `python scripts/demo.py --no-llm` runs it on rules only.

### 4. Tests

```bash
pytest                      # live model tests are excluded; no keys or models needed
pytest -m live              # real providers: needs keys or a local server in .env
ruff check .
```

The company app runs as a real HTTP server inside the test session. GitHub Actions runs the tests
and the demo on Linux, Windows and macOS for every push. On Linux, `scripts/capped.sh pytest` runs a
command in a memory-capped systemd scope (default 1.5 GB, no swap), so a runaway process is killed
instead of freezing the machine.

## Local models

Ollama and LM Studio both serve models through the same OpenAI-compatible API the cloud providers
use, so either one (or both) can do every model job: reading the request, planning, extracting
fields and the critic check. With no cloud key set, nothing leaves the machine and a local model
does all of them, except where a reply cached from an earlier run is reused (see Limitations).
With cloud keys set as well, local models do not plan by default (see `LLM_PLANNER` above). A weak
model cannot cause a wrong write: its replies go through the same validation and grounding checks,
and a reply that fails them is replaced by the next provider or the rule-based fallback. It can
only make a task slower, and time spent waiting on models does not count against the task's time
limit.

Two settings matter for any local server:

- **Context length 8192 or more.** A full invoice (up to 20,000 characters) plus the prompt does
  not fit in the common default of 4096, and a cut-off invoice cannot be read.
- **Memory.** A 3B model needs about 3 GB of free RAM at that context length. On a machine with
  8 GB or less, run the model on another machine and connect through an SSH tunnel (below).

| Model (Ollama / LM Studio name) | Download | Notes |
|---|---|---|
| `qwen2.5:3b` / `qwen2.5-3b-instruct` | about 2 GB | the default. Measured on a 4-core laptop CPU with no cloud key: the sample task in about 25 s once the model is loaded (the plan is about half of it), about a minute for the first task; it misreads the vendor in "book the newest Globex Ltd bill" and asks for it |
| `qwen2.5:7b` / `qwen2.5-7b-instruct` | about 5 GB | a bigger model of the same family; wants a GPU or 16 GB of RAM |
| `llama3.2:3b` / `llama-3.2-3b-instruct` | about 2 GB | not recommended: 1 of the 4 live tests on the same laptop, at half the speed |

Pick one with `OLLAMA_MODEL=` or `LMSTUDIO_MODEL=` in `.env`; `worker doctor` warns if that name
is not on the server and lists what is. Try a model with `OLLAMA_MODEL=… pytest -m live` before
relying on it. A model that is too weak does not cause wrong writes: in the runs above every miss
ended as a question or a stop with nothing written. Models that think out loud (`<think>…</think>`)
work too: the thinking is stripped before the reply is read, but they are slower.

### Ollama (Windows, macOS, Linux)

1. Install it from https://ollama.com/download. On Windows and macOS it runs in the background
   (tray or menu bar icon).
2. Set the context length, then restart Ollama (quit it from the tray or menu bar and start it again):
   - Windows (PowerShell): `setx OLLAMA_CONTEXT_LENGTH 8192`
   - macOS: `launchctl setenv OLLAMA_CONTEXT_LENGTH 8192`
   - Linux: `sudo systemctl edit ollama`, add `[Service]` and `Environment="OLLAMA_CONTEXT_LENGTH=8192"`,
     then `sudo systemctl restart ollama`
   - Newer versions also have a context length setting in the app's Settings.
3. `ollama pull qwen2.5:3b` (and any other model you want to try).
4. In `.env`: `OLLAMA_BASE_URL=http://localhost:11434/v1`, then `worker doctor`.

With Docker (any OS, including Docker Desktop on Windows), `deploy/ollama/` starts Ollama with hard
memory and CPU limits and the right context length:

```bash
cd deploy/ollama
docker compose up -d --wait
docker compose exec ollama ollama pull qwen2.5:3b
```

See `deploy/ollama/README.md` for the limits, a GPU option and running it without Docker.

### LM Studio (Windows, macOS, Linux)

1. Install it from https://lmstudio.ai and open it once (this also installs the `lms` command).
2. Download a model: the Discover tab, search "Qwen2.5 3B Instruct", or `lms get qwen2.5-3b-instruct`.
3. Load it with a context length of 8192: `lms load qwen2.5-3b-instruct --context-length 8192`, or set
   "Context Length" in the load dialog. If you skip this, LM Studio may load the model on the first
   request with a shorter default.
4. Start the server: Developer tab → Start Server, or `lms server start`. It listens on
   http://localhost:1234.
5. In `.env`: `LMSTUDIO_BASE_URL=http://localhost:1234/v1` and `LMSTUDIO_MODEL=` the name `lms ls`
   shows, then `worker doctor`. If you switch on authentication in LM Studio, also set `LMSTUDIO_API_KEY`.

### Troubleshooting

- **`worker doctor`: "nothing answering at http://localhost:…"**: the model server is not running.
  Start Ollama, or in LM Studio start the server (Developer tab) and load a model.
- **"model '…' not listed"**: set `OLLAMA_MODEL` / `LMSTUDIO_MODEL` in `.env` to one of the names
  doctor lists (`ollama list` / `lms ls`).
- **`ollama pull` keeps failing with "connect: network is unreachable" and addresses like
  `[2606:…]`**: the network hands out IPv6 addresses but cannot route IPv6 traffic, and Ollama's
  downloader does not fall back to IPv4. Fix IPv6 on the router, or switch IPv6 off for that
  network connection in the system's network settings, then pull again. The worker itself is not
  affected: its connections fall back to IPv4.
- **A task with a local model takes a minute or more**: normal for a 3B model on a CPU, and most
  of it is the plan. With cloud keys set, `LLM_PREFER=local` already skips local planning; with
  local models only, `LLM_PLANNER=template` does. Otherwise keep `LLM_PREFER=cloud`, or use a GPU.

### A model on another machine

Keep the model server bound to localhost on that machine (neither Ollama nor LM Studio requires a
key by default) and reach it through an SSH tunnel from the worker machine:

```bash
ssh -N -L 11434:localhost:11434 user@model-host     # Ollama; use 1234:localhost:1234 for LM Studio
```

`OLLAMA_BASE_URL=http://localhost:11434/v1` then works as if the model ran locally. Windows 10 and
11 include `ssh` in PowerShell.

## What a run looks like

```
• understood: process_invoice, vendor=Acme Corp
• plan (template): s1 find_documents → s2 read_document → s3 extract_fields → s4 app_create
▶ s1 find_documents query=Acme Corp
  ✓ s1 path=acme_corp_INV-1057.pdf, vendor=Acme Corp, invoice_number=INV-1057, invoice_date=2026-09-28
▶ s2 read_document path=acme_corp_INV-1057.pdf
  ✓ s2 acme_corp_INV-1057.pdf (775 chars)
▶ s3 extract_fields
  ✓ s3 Acme Corp INV-1057, 4250.00 USD, due 2026-10-28 [rules]
▶ s4 app_create invoice={…}
  ✓ s4 #1: created
• verification: verified (17/17 checks passed)

■ SUCCESS  Acme Corp INV-1057 (4250.00 USD, due 2026-10-28) is record #1 in the company app
(created); verified against the app and the source document
```

When it needs a person it stops with `NEEDS_INPUT` and a numbered question. Answer at the prompt,
or later with `worker answer <task> "<number or text>"`. Every task leaves `runs/<task>/` behind:
`state.json` (resumable state), `trace.jsonl` (every event, arguments and timings), `report.md`
(outcome, plan, verification evidence, decisions) and `llm/` (every model request and reply).

## Architecture

```mermaid
flowchart LR
    R(["request"]) --> U["understand<br/>model or rules;<br/>values must appear<br/>in the request"]
    U --> P["plan<br/>model plan, validated<br/>(one repair turn);<br/>else the intent's template"]
    P --> E["execute<br/>typed tools · retries ·<br/>approval gate ·<br/>bounded replanning"]
    E --> V["verify<br/>fresh reads of the app<br/>and the source document"]
    V --> S(["SUCCESS / PARTIAL / FAILED<br/>+ report.md"])
    U -. missing vendor .-> Q[["NEEDS_INPUT<br/>question or approval"]]
    E -. ambiguity, issues, approval .-> Q
    Q -. worker answer .-> E
    E <--> T[("documents folder<br/>company app (HTTP)")]
    M{{"model chain<br/>cloud: Gemini → Groq → OpenRouter<br/>local: Ollama / LM Studio"}} -. advises .-> U & P & E
```

| Part | Where | What it does |
|---|---|---|
| Contracts | `worker/schemas.py` | `TaskSpec`, `Plan`/`Step`, `ToolResult`, `Verification`, `TaskState`: the only things components exchange |
| Intents | `worker/agent/intents.py` | everything task-specific: the phrasings that state it, required parameters and tools, the writes it may make and where their values must come from, template plan, verifier, description |
| Understanding | `worker/agent/understand.py` | which task, decided in code from what the request states; model reading with a grounding check, rule-based reader as fallback; missing parameters computed in code |
| Planner | `worker/agent/planner.py` | `$ref` wiring between steps, `validate_plan` (tools, arguments, types, references, required tools, user-only arguments, the task's write rules, selecting what was asked), templates, replanning |
| Executor | `worker/agent/executor.py` | the loop; state saved after every transition; retries with backoff; write checks right before each write; approval gate; time and step budgets; resume after a crash |
| Tools | `worker/tools/` | `find_documents`, `read_document`, `extract_fields`, `app_search`, `app_get`, `app_create`, `app_update`, each with a typed argument model |
| Verifier | `worker/agent/verifier.py` | trusts no tool output: its own HTTP client, re-reads the source document, compares stored records with what was meant |
| Policy | `worker/safety/policy.py` | which writes need human approval, and what an approval covers |
| Model layer | `worker/llm/` | one client for every OpenAI-compatible API, cloud or local: fallback chain, retries, resting rate-limited providers, budgets, disk cache, call log, JSON schema validation |
| Web page | `worker/web/` | `worker serve`: a thin FastAPI layer over the same `Worker` and run store as the CLI; tasks run in background threads; localhost only |
| Company app | `company_app/` | FastAPI + SQLite accounts-payable service with an HTML view and fault injection; imports nothing from `worker` |

## Design decisions

- **Models advise, code decides.** Model replies must validate against a pydantic schema. Values
  a model reports (vendor, invoice number, field snippets) must appear verbatim in the request or
  document, or they are dropped. A model can never set the arguments reserved for a person's answer
  (`accept_issues`, `accept_unreadable`, `on_conflict`, `currency`); plans that try are rejected.
- **Only plainly stated tasks run.** Which task a request asks for is decided in code from what it
  states. A negated request ("don't mark it paid") or one asking for something the worker never does
  (delete, void, refund, pay, unmark, change) is refused with nothing written. A request that names
  an invoice but states no task, or states two, gets a question. A model's reading of the task is used
  only when it is the one task the request states; otherwise the user is asked.
- **Two extractors, merged per field.** The rule-based extractor always runs; with a model
  available both run, and a disagreement on any field becomes a question rather than a guess. An
  optional critic (a second model, preferably from another provider) checks the total, due date and
  invoice number; it can only add doubt, never remove it. Enable it with `CRITIC_ENABLED=1`.
- **Validated plans, template fallback.** Besides tools and arguments, each task has rules on where
  the values it writes come from. The invoice to enter must be a reference to an `extract_fields`
  output whose text is a `read_document` output whose path is a `find_documents` output: never an
  invoice, text or path written out in the plan. The record to mark paid must be a reference to the
  record an `app_search` selected (never a written-out id), and the change must be exactly
  `{"status": "paid"}`. A task may only use its own write tool, and its search must be for the
  requested vendor and invoice number, or the latest invoice. Replans follow the same rules. A model
  plan gets one repair turn with the validation errors, then the intent's template plan is used. A
  plan whose arguments turn out wrong at run time (bad reference, invalid input) is replanned at most
  `max_replans` times; template plans never are.
  Which model may plan depends on the setup (`LLM_PLANNER`): a slow local model plans only when it
  is the only model there is, so an offline setup keeps its whole workflow.
- **Every write is checked again right before it runs.** With the references resolved, the invoice
  must equal the fields of a finished `extract_fields` step of this task, computed again from
  snippets that are all in the text of a document this task found and read; that document must be
  from the requested vendor and be the requested invoice, or else the latest one. An update must
  target the record this task's search selected, from the requested vendor (and the requested
  invoice, or else a search for the latest), and change only the status to paid. Otherwise the write
  is refused and nothing is written, even when a plan got past validation or a step returned
  tampered values. Just before a write, the
  company-app records it depends on are read again: if they changed while the task waited (a newer
  invoice, a changed record), the search runs again and the write follows the current record.
- **Writes are idempotent by construction.** `app_create` looks for the record first, sends an
  `Idempotency-Key` derived from the content, and when the outcome of a write is unknown (timeout,
  5xx) reads back before reporting anything. Retrying is therefore always safe, and a crash right
  after a write resumes without a duplicate. Right before a request leaves, the task saves what it
  is sending and the record as it was. When the outcome is lost (a crash, or a timeout whose
  read-back failed too), it reads the app before sending or asking anything again: a change that
  is there now, was not there before, with nothing else about the record changed, completes as this
  task's own write; one that is not there is sent again under the same approval; if the app cannot
  be read, the task stops without sending.
- **Approval is policy, in code.** Amounts at or above 10,000.00, a currency other than USD,
  overwriting a record, and every update to an existing record need a person's approval. The
  question for an update shows the record id, vendor, invoice number, amount, current status and the
  exact change. An approval covers one exact write: the tool, its resolved arguments and the record
  the question showed. If anything differs when the write is about to run (an answer changed it, a
  newer invoice or a changed record after a wait or a crash, a replanned step), it is asked again.
- **Independent verification decides the status.** `SUCCESS` means the verifier confirmed the
  outcome in the company app (and, for entered invoices, that every extracted value is still in the
  source document and no newer invoice was skipped). A write that cannot be confirmed is `PARTIAL`;
  a confirmed wrong state is `FAILED` with "manual review needed".
- **Everything is bounded.** Steps, retries, replans, model calls, critic calls, wall-clock time,
  HTTP and model timeouts, document size, PDF pages and text length all have limits in
  `config.toml`; hitting one ends the task with a clear reason.
- **No agent framework.** The loop is about 400 lines of plain Python, so every decision is visible
  in the trace and testable without mocking a framework.

## Failure matrix

Every row is an end-to-end test against the real company app (`tests/test_scenarios.py`,
`tests/test_llm.py`, `tests/test_mark_paid.py`, `tests/test_execution.py`, `tests/test_safety.py`).

| Situation | What the worker does | Result |
|---|---|---|
| Request names no vendor | asks which vendor | continues |
| Vendor name matches two vendors ("Acme") | asks which one | continues |
| Vendor not on file | lists the vendors it has | FAILED |
| Latest document is unreadable (corrupt PDF) | never skips it silently: offers the latest readable one or abort | asks |
| Two invoices from the vendor share the latest date | asks which one; nothing is written until answered | asks |
| Invoice has no due date | asks before entering it without one | asks |
| Subtotal + tax ≠ total | asks; abort writes nothing | asks |
| Invoice in another currency (any ISO 4217 code, common symbols and names) | keeps it; non-USD needs approval | asks |
| Currency symbol shared by several currencies (¥, kr, Rs; $ when the default is not a dollar) | asks which one | asks |
| No currency next to the total or in a "Currency:" line | asks before entering it as USD | asks |
| Currency the worker does not recognise | refuses to guess; nothing written | FAILED |
| Amount with more than 2 decimals, or in a format like 1.234,56 | refuses instead of rounding or misreading | FAILED |
| Model and rules read a field differently | asks | asks |
| Model value not in the document | uses the rule-based value, with a note | continues |
| Critic doubts a value | asks | asks |
| Model plan invalid | one repair turn, then the template plan | continues |
| Model plan writes a made-up invoice or record id, changes more than the status, skips finding or reading the document, or picks another vendor or invoice | rejected like any invalid plan: one repair turn, then the template plan | continues |
| A write whose values did not come from this task's document or search, or for another vendor or an older invoice than asked (validation bypassed, tampered extraction) | refused right before the write | FAILED, nothing written |
| Plan argument wrong at run time | replans the remaining steps (bounded) | continues / FAILED |
| No model reachable (or no keys) | rule-based reader, template plan, rule-based extractor | continues |
| Company app returns 503 | retries with backoff | SUCCESS |
| Company app down | bounded retries | FAILED |
| Write saved, then the app answers 500 | read-back confirms it | SUCCESS, one record |
| Write slower than the timeout | retry replays via the idempotency key | SUCCESS, one record |
| Invoice already entered | no write | SUCCESS |
| A different record with the same number exists | asks to overwrite, then asks for approval | asks |
| Amount at or above the threshold | approval; deny writes nothing | asks |
| App stores something other than what it echoes | the verifier catches it | FAILED, manual review |
| Write done but the app becomes unreadable | cannot confirm | PARTIAL |
| Process killed right after a write | `worker resume` reads the app and completes it as this task's write: no second write, no second approval | SUCCESS |
| Process killed while sending, before the write landed | `worker resume` sends it under the same approval | SUCCESS |
| Process killed after sending, and the app cannot be read on resume | stops without sending again | FAILED, check the record |
| Write landed, but its reply and the read-back were both lost | the retry reads the app and credits the earlier attempt | SUCCESS |
| A tool raises (a bug) | task ends cleanly with the traceback in the trace | FAILED |
| Step or time budget used up | stops | FAILED (PARTIAL if something was written) |
| Request is not a supported task | says so | FAILED |
| Request is negated, or asks to delete, void, refund, pay, unmark or change an invoice | refuses | FAILED, nothing written |
| Request names an invoice but states no task, or two; or a model reads it as a task it does not state | asks which task | asks |
| Mark paid: approved / denied / already paid | update / nothing changes / "no change needed" | SUCCESS / FAILED / SUCCESS |
| Mark paid: a newer invoice or a changed record while the approval waits, or before a resume | searches again, asks again for the current record | asks |

## Adding a task type

The second task, "Mark the latest Acme Corp invoice as paid", was added without touching the
executor, planner, tools or policy. Files changed:

- `worker/agent/intents.py`: the `mark_invoice_paid` intent (the phrasing that states it, "mark … paid";
  required parameter `vendor`; required tool `app_update`; its write rule: `app_update` only, the id
  from the record its search selected, the change exactly `{status: paid}`, checked on the plan and
  again right before the write; its search must be for the requested vendor; template
  `app_search pick=latest → app_update {status: paid}`; description; and an example request, whose
  template plan is the worked example a model plans from).
- `worker/agent/verifier.py`: `verify_mark_paid` (the record is the requested or the latest one, it
  is the one that was updated, its status is `paid`, every other field is unchanged).
- `tests/test_mark_paid.py` and a live test in `tests/test_live.py`.

The model reader picks up new intents from their descriptions; its reading is used when the request
states the task in one of the intent's phrasings.

## Models, APIs and frameworks

| | Used for |
|---|---|
| Groq (`openai/gpt-oss-120b`, free tier) | first cloud choice for understanding, planning, extraction and the critic |
| Google Gemini (`gemini-flash-latest`, AI Studio free tier, a small daily quota) | next cloud choice for the same roles (the critic prefers it when Groq did the extraction) |
| OpenRouter (`nvidia/nemotron-3-super-120b-a12b:free`) | last cloud choice |
| Ollama (`qwen2.5:3b`) and LM Studio (`qwen2.5-3b-instruct`), optional | every role, on this machine or another one ([Local models](#local-models)) |
| FastAPI, uvicorn, SQLite | the simulated company app; FastAPI also serves the web page |
| httpx, pydantic v2, pypdf, python-dotenv, rich | HTTP, schemas and validation, PDF text, config, CLI |
| pytest, ruff, fpdf2 | tests, lint, generating the sample PDFs (`scripts/make_invoices.py`) |

All providers are reached through their OpenAI-compatible chat endpoints with `temperature 0`,
the preferred group (`LLM_PREFER`) first. Per provider: a timeout moves on to the next one; a
connection error does too, and skips that provider for 30 s; a 429 waits once if `Retry-After` is at
most 10 s, otherwise moves on and skips that provider for as long as it asks (60 s if it does not
say, at most 15 min); a 5xx is retried once; 401/403/404 skips that provider for the rest of the
process; an invalid reply gets one repair turn. Replies are cached on disk, so `worker replay <task>`
reruns a task offline with the same model answers. A plan the planner rejected is removed from the
cache, so the next run asks a model again instead of getting the same plan back.

## CLI

```
worker run "<request>" [--non-interactive] [--no-llm] [--offline] [--critic]
worker answer TASK "<answer>"     worker resume TASK      worker replay TASK
worker status [TASK]              worker trace TASK       worker doctor
worker serve [--port 8800] [--no-llm] [--critic]      the same as a web page
```

`TASK` is a task id, `last`, or a unique prefix. Exit codes: 0 SUCCESS, 1 FAILED, 2 PARTIAL,
3 NEEDS_INPUT. Settings live in `config.toml`; keys and overrides (`<PROVIDER>_MODEL`,
`<PROVIDER>_BASE_URL`, `LLM_PREFER`, `LLM_PLANNER`, `COMPANY_APP_URL`, `CRITIC_ENABLED`) in `.env` (see
`.env.example`).

## Limitations

- No OCR: scanned or image-only PDFs are reported as unreadable.
- A write whose outcome was lost is credited to the task by reading the record: the change is
  there, was not there when the request was sent, and nothing else about the record changed. If
  someone else made the identical change in between, it is credited to this task too (the read-back
  after a timeout assumes the same). The company app keeps no record of which request made an
  update that would tell them apart.
- Two records in the company app from the same vendor with the same invoice date are not asked
  about (two such documents are): the one entered last counts as the latest. The approval question
  for the update names the record.
- Model replies are cached by prompt, not by provider. After a cloud key is removed, a request seen
  before still gets the cached cloud reply for reading the request and extracting fields (the call
  log marks it cached; nothing is sent). A cached plan is used only if its provider may still plan.
  For a run that uses only the local model, clear `.cache/llm` first.
- Which task a request asks for is read strictly. A phrasing outside the intents' patterns gets a
  question, and a request with any negation ("not", "never", "don't") or a word such as "change",
  "update", "cancel" or "payment" is refused, even when the word is harmless there ("not the old one",
  a vendor named "Change Ltd"). Rephrase it plainly.
- Single user. The web page runs each task in one thread at a time, but nothing stops the CLI from
  answering or resuming the same task at the same moment; use one or the other for a given task.
- The rule-based extractor is tuned to common invoice layouts (labelled fields, a "Total" line).
  Unusual layouts depend on a model, and then still need the model's values to be in the document.
- Free-tier rate limits: a rate-limited provider is skipped for a while and the next one (or a
  local model) is used; the per-task model budget (8 calls) can still run out, after which the
  rule-based paths take over.
- Currencies are recognised from the active ISO 4217 codes, common symbols (€, £, ₹, ¥, HK$, R$, …)
  and a few names ("euros", "US dollars"). Anything else is refused, not guessed.
- Amounts must fit in cents and use `1,234.56` notation: 3-decimal currencies (KWD, BHD, …) and the
  `1.234,56` format are refused rather than rounded or misread. The rule-based extractor also needs
  amounts written with two decimals.
- Day/month-ambiguous dates such as 03/04/2026 are refused rather than guessed.
- The company app is simulated. Real systems would need an adapter per API, and the verifier can
  only check what the API exposes.

## Assumptions

- All documents and records are synthetic. Free model tiers may use prompts for training, so real
  invoices should not be sent to them.
- "Latest" means the latest invoice date on the document (or, in the company app, the latest
  invoice date and then the newest record), not the file's modification time.
- An invoice is identified by vendor (case, punctuation and spacing ignored) plus invoice number
  (case ignored).
- Amounts are stored in the invoice's own currency; there is no conversion. The approval threshold
  applies to the amount as written, and any non-USD invoice needs approval anyway.
- A bare "$" means the default currency (USD), as it would for a US accounts-payable team; the
  report notes it. With a non-dollar default currency, "$" is asked about like "¥".

## Future work

- OCR for scanned invoices, behind the same grounding checks.
- Several users: sign-in, roles (who may approve what) and an audit of who approved each write,
  so the web page can be shared beyond one computer.
- More task types (void an invoice, change a due date, reconcile a statement) as new intents.
- Provider-native structured output where available, instead of validate-and-repair.
- Adapters for real accounting APIs, with the same idempotency and read-back rules.

## Layout

```
company_app/        simulated accounts-payable service (FastAPI + SQLite, fault injection)
worker/agent/       intents, understanding, planner, executor, verifier, report, run store
worker/tools/       document and company-app tools, field extraction
worker/llm/         model client and prompts
worker/safety/      approval policy
worker/cli.py       command-line interface
worker/web/         web page (`worker serve`)
data/invoices/      sample invoices (PDF and text), data/ground_truth.json
deploy/ollama/      Ollama in Docker with memory limits: compose file, setup script, README
scripts/            demo.py, capped.sh (memory cap on Linux), make_invoices.py
.github/workflows/  tests and demo on Linux, Windows and macOS
tests/              unit, scenario and live tests
```
