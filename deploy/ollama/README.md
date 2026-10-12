# Ollama in Docker, with hard limits

A local model can do every model job the cloud providers do: reading the request, planning,
extracting fields and the critic check. This folder runs Ollama in Docker with explicit memory and
CPU limits, so a model can never take the host down. For a plain install of Ollama or LM Studio,
see "Local models" in the main README.

Run it on a machine with memory to spare. On a laptop with 8 GB or less, run it on another machine
and connect through an SSH tunnel (below).

## Run it

Needs Docker with Compose v2 (Docker Desktop on Windows and macOS) and about 4 GB of free RAM for
the default `qwen2.5:3b`. Any OS:

```bash
docker compose up -d --wait
docker compose exec ollama ollama pull qwen2.5:3b
```

Or, on Linux and macOS, `./setup.sh` does the same and then sends one test request
(`OLLAMA_MODEL=qwen2.5:7b ./setup.sh` for a bigger model; raise `mem_limit` first).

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
uncomment the `deploy:` block (needs `nvidia-container-toolkit` on Linux; Docker Desktop on Windows
supports it through WSL 2).

`docker compose down` stops it and keeps the downloaded models; `docker compose down -v` removes them too.

## Connect the worker

On the same machine, put this in the worker's `.env`:

```bash
OLLAMA_BASE_URL=http://localhost:11434/v1
# OLLAMA_MODEL=qwen2.5:3b   # if you pulled a different model
# LLM_PREFER=local          # ask the local model before the cloud providers
# CRITIC_ENABLED=1          # also let it double-check extracted fields
```

From another machine, open an SSH tunnel to the Ollama host first and leave it running; the same
`OLLAMA_BASE_URL` then works:

```bash
ssh -N -L 11434:localhost:11434 user@ollama-host
```

`python -m worker doctor` shows whether Ollama answers, whether the model is there, and the order
providers are asked in. Ollama calls get a 90 s timeout (`timeout_s` in `config.toml`) because CPU
inference is slow, and the first call also loads the model. The critic prefers a different
provider from the one that extracted the fields.

## Without Docker

On Linux, run `ollama serve` inside a memory-capped systemd scope with the same settings:

```bash
systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 -p CPUQuota=400% \
  env OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 OLLAMA_KEEP_ALIVE=5m OLLAMA_CONTEXT_LENGTH=8192 \
  ollama serve
ollama pull qwen2.5:3b      # in another shell
```

`ollama serve` listens on `127.0.0.1:11434` by default, so the same SSH tunnel works. On Windows and
macOS, use the Ollama app as described in the main README.
