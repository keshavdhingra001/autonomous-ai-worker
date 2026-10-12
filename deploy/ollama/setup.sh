#!/usr/bin/env bash
# Start Ollama with the limits in docker-compose.yml, pull a model, and smoke-test it.
# Run on the machine that hosts the model (Linux or macOS; on Windows see README.md):
#
#   ./setup.sh
#   OLLAMA_MODEL=qwen2.5:7b ./setup.sh
set -euo pipefail
cd "$(dirname "$0")"
MODEL="${OLLAMA_MODEL:-qwen2.5:3b}"
URL="http://127.0.0.1:11434"

docker compose up -d
cid="$(docker compose ps -q ollama)"
echo "waiting for ollama to become healthy..."
status=starting
for _ in $(seq 1 60); do
  status="$(docker inspect -f '{{.State.Health.Status}}' "$cid" 2>/dev/null || echo starting)"
  [ "$status" = healthy ] && break
  sleep 2
done
if [ "$status" != healthy ]; then
  echo "ollama did not become healthy (status: $status); see: docker compose logs ollama" >&2
  exit 1
fi

docker compose exec -T ollama ollama pull "$MODEL"

echo "smoke test (the first call loads the model and can take a minute on CPU)..."
body="$(printf '{"model": "%s", "temperature": 0, "messages": [{"role": "user", "content": "Reply with only this JSON: {\\"ok\\": true}"}]}' "$MODEL")"
reply="$(curl -fsS --max-time 180 "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "$body")"
if ! grep -q '"choices"' <<<"$reply"; then
  echo "unexpected reply: $reply" >&2
  exit 1
fi
echo "ok: $MODEL answers on $URL/v1"
echo "next, in the worker's .env: OLLAMA_BASE_URL=http://localhost:11434/v1"
echo "(from another machine, first: ssh -N -L 11434:localhost:11434 <user>@<this host>)"
