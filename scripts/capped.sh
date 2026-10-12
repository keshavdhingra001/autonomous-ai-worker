#!/usr/bin/env bash
# Run a command inside a memory-capped systemd scope. If the process (or anything it
# spawns) exceeds the cap, the kernel kills only that scope instead of pushing the
# machine into swap and freezing it. Swap is disabled for the scope for the same reason.
#
#   scripts/capped.sh .venv/bin/pytest
#   MEM_MAX=800M scripts/capped.sh .venv/bin/worker run "..."
set -euo pipefail
MEM="${MEM_MAX:-1500M}"
if command -v systemd-run >/dev/null 2>&1 && systemd-run --user --scope -q true >/dev/null 2>&1; then
  exec systemd-run --user --scope -q -p MemoryMax="$MEM" -p MemorySwapMax=0 -- "$@"
fi
echo "capped.sh: systemd user scopes unavailable; running without a memory cap" >&2
exec "$@"
