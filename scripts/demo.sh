#!/usr/bin/env bash
# A short tour of the worker against a freshly reset simulated company app:
#   1. happy path               2. ambiguous vendor (a question, answered)
#   3. a write that fails after it was saved (read-back, no duplicate)
#   4. amount above the approval threshold (approval)   5. second task type: mark an invoice paid
#
#   scripts/demo.sh             # uses models when keys are in .env, rule-based fallbacks otherwise
#   scripts/demo.sh --no-llm    # extra flags go to every `worker run` / `worker answer`
#
# The app runs on DEMO_PORT (default 8799) with its own database, var/demo.db, and is reset first.
set -euo pipefail
cd "$(dirname "$0")/.."

PORT="${DEMO_PORT:-8799}"
export COMPANY_APP_URL="http://127.0.0.1:$PORT"
PY=.venv/bin/python
FLAGS=("$@")
APP_PID=""

cleanup() { if [ -n "$APP_PID" ]; then kill "$APP_PID" 2>/dev/null || true; fi; }
trap cleanup EXIT

if curl -fs "$COMPANY_APP_URL/health" >/dev/null 2>&1; then
  echo "using the company app already running on $COMPANY_APP_URL (it will be reset)"
else
  mkdir -p var
  MEM_MAX=500M scripts/capped.sh "$PY" -m company_app --port "$PORT" --db var/demo.db >var/demo-app.log 2>&1 &
  APP_PID=$!
  for _ in $(seq 1 50); do
    curl -fs "$COMPANY_APP_URL/health" >/dev/null 2>&1 && break
    sleep 0.2
  done
  curl -fs "$COMPANY_APP_URL/health" >/dev/null || { echo "company app did not start; see var/demo-app.log" >&2; exit 1; }
fi
curl -fsS -X POST "$COMPANY_APP_URL/admin/reset" >/dev/null

# Exit codes 1-3 (FAILED / PARTIAL / NEEDS_INPUT) are expected outcomes here, not script errors.
worker() { MEM_MAX=800M scripts/capped.sh "$PY" -m worker "$@" || true; }
section() { printf '\n\033[1m=== %s ===\033[0m\n' "$1"; }
fault() { curl -fsS -X POST "$COMPANY_APP_URL/admin/faults" -H 'Content-Type: application/json' -d "$1" >/dev/null; }

section "1. Happy path"
worker run --non-interactive "${FLAGS[@]}" \
  "Find the latest invoice from Acme Corp, extract amount and due date, enter it, confirm"

section "2. Ambiguous vendor: 'Acme' matches two vendors, so the worker asks"
worker run --non-interactive "${FLAGS[@]}" "Process the latest invoice from Acme"
worker answer --non-interactive "${FLAGS[@]}" last "Acme Industries"

section "3. The app saves the invoice, then answers 500: read-back confirms it, nothing is written twice"
fault '{"op": "create", "mode": "commit_then_500"}'
worker run --non-interactive "${FLAGS[@]}" "Please book the newest Globex Ltd invoice"

section "4. Amount above the approval threshold: nothing is written until approved"
worker run --non-interactive "${FLAGS[@]}" "Process the latest invoice from Zenith Traders"
worker answer --non-interactive "${FLAGS[@]}" last approve

section "5. A second task type: mark the Acme Corp invoice as paid (every update needs approval)"
worker run --non-interactive "${FLAGS[@]}" "Mark the latest Acme Corp invoice as paid"
worker answer --non-interactive "${FLAGS[@]}" last approve

section "Records in the company app"
"$PY" - "$COMPANY_APP_URL" <<'EOF'
import json, sys, urllib.request
for r in json.load(urllib.request.urlopen(f"{sys.argv[1]}/api/invoices", timeout=5))["invoices"]:
    print(f"#{r['id']:<3} {r['vendor']:<18} {r['invoice_number']:<9} {r['amount']:>9} {r['currency']}"
          f"  invoice {r['invoice_date']}  due {r['due_date'] or '-':<10}  {r['status']}")
EOF

section "Tasks"
worker status

if [ -t 0 ] && [ -n "$APP_PID" ]; then
  echo
  read -rp "Open $COMPANY_APP_URL/ in a browser to see the records; press Enter to stop the app. " _
fi
