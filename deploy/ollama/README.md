# Optional local critic (Ollama)

The critic is a second model that checks the extracted total, due date and invoice number against
the document before anything is written. It can only add doubt: a claim it does not support turns
into a question for the user. Without it the worker behaves exactly the same, minus that check.

The critic role is served by Groq (cloud) or by this Ollama instance. Run Ollama on **another
machine** with memory to spare, never next to the worker on a small laptop.

## Run it (Docker)

Needs Docker with Compose v2 and about 4 GB of free RAM for the default `qwen2.5:3b`.

```bash
./setup.sh                          # compose up, wait for health, pull the model, smoke test
OLLAMA_MODEL=qwen2.5:7b ./setup.sh  # a bigger model (raise mem_limit first)
```

Limits in `docker-compose.yml`:

| setting | value | why |
|---|---|---|
| `mem_limit` / `memswap_limit` | 6g / 6g | hard cap, no swap: past it the container is killed, not the host |
| `cpus` | 4 | leaves the rest of the machine usable |
| `OLLAMA_MAX_LOADED_MODELS` | 1 | one model in memory at a time |
| `OLLAMA_NUM_PARALLEL` | 1 | one request at a time (no per-slot memory multiplication) |
| `OLLAMA_KEEP_ALIVE` | 5m | unloads the model when idle |
| `OLLAMA_CONTEXT_LENGTH` | 8192 | a full document (up to 20k chars) plus the prompt |

The port is bound to `127.0.0.1` only, because Ollama has no authentication. For an NVIDIA GPU,
uncomment the `deploy:` block (needs `nvidia-container-toolkit`).

`docker compose down` stops it and keeps the downloaded models; `docker compose down -v` removes them too.

## Connect the worker

On the worker machine, open an SSH tunnel to the Ollama host and leave it running:

```bash
ssh -N -L 11434:localhost:11434 user@ollama-host
```

Then in the worker's `.env`:

```bash
OLLAMA_BASE_URL=http://localhost:11434/v1
CRITIC_ENABLED=1            # or pass --critic to a single `worker run`
# OLLAMA_MODEL=qwen2.5:3b   # if you pulled a different model
```

`python -m worker doctor` shows whether the critic is enabled and which provider serves it.

Providers are tried in the order of `config.toml`, and the critic prefers a different provider
from the one that extracted the fields. Groq comes first; to always use the local model, remove
`"critic"` from Groq's `roles`. Ollama calls get a 90 s timeout (`timeout_s` in `config.toml`)
because CPU inference is slow, and the first call also loads the model.

## Without Docker

Run `ollama serve` inside a memory-capped systemd scope with the same settings:

```bash
systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 -p CPUQuota=400% \
  env OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 OLLAMA_KEEP_ALIVE=5m OLLAMA_CONTEXT_LENGTH=8192 \
  ollama serve
ollama pull qwen2.5:3b      # in another shell
```

`ollama serve` listens on `127.0.0.1:11434` by default, so the same SSH tunnel works.
