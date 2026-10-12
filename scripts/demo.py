"""A short tour of the worker against a freshly reset simulated company app:
  1. happy path               2. ambiguous vendor (a question, answered)
  3. a write that fails after it was saved (read-back, no duplicate)
  4. amount above the approval threshold (approval)   5. second task type: mark an invoice paid

    python scripts/demo.py             # uses models when .env has keys or a local server, rules otherwise
    python scripts/demo.py --no-llm    # extra flags go to every `worker run` / `worker answer`

The app runs on DEMO_PORT (default 8799) with its own database, var/demo.db, and is reset first.
Works the same on Windows, macOS and Linux; on Linux every process runs under scripts/capped.sh.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx
from rich.console import Console

ROOT = Path(__file__).resolve().parent.parent
PORT = int(os.environ.get("DEMO_PORT", "8799"))
URL = f"http://127.0.0.1:{PORT}"
console = Console(highlight=False, soft_wrap=True)
crashed: list[str] = []


def capped(mem: str) -> tuple[list[str], dict[str, str]]:
    """Command prefix and environment that put a process under a memory cap, where the OS allows it."""
    if sys.platform.startswith("linux") and shutil.which("systemd-run"):
        return [str(ROOT / "scripts" / "capped.sh")], {"MEM_MAX": mem}
    return [], {}


def healthy() -> bool:
    try:
        return httpx.get(f"{URL}/health", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def start_app() -> subprocess.Popen | None:
    if healthy():
        console.print(f"using the company app already running on {URL} (it will be reset)")
        return None
    (ROOT / "var").mkdir(exist_ok=True)
    prefix, env = capped("500M")
    log = open(ROOT / "var" / "demo-app.log", "w", encoding="utf-8")  # noqa: SIM115 (lives as long as the app)
    app = subprocess.Popen([*prefix, sys.executable, "-m", "company_app", "--port", str(PORT),
                            "--db", str(ROOT / "var" / "demo.db")],
                           cwd=ROOT, env={**os.environ, **env}, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(50):
        if healthy():
            return app
        time.sleep(0.2)
    stop_app(app)
    sys.exit("company app did not start; see var/demo-app.log")


def stop_app(app: subprocess.Popen | None) -> None:
    if app is None or app.poll() is not None:
        return
    app.terminate()
    try:
        app.wait(timeout=5)
    except subprocess.TimeoutExpired:
        app.kill()


def worker(*args: str) -> None:
    """One CLI call, as a user would make it. Exit codes 1-3 (FAILED / PARTIAL / NEEDS_INPUT) are
    expected outcomes here, not demo errors; anything else is a crash."""
    prefix, env = capped("800M")
    code = subprocess.run([*prefix, sys.executable, "-m", "worker", *args], cwd=ROOT,
                          env={**os.environ, **env, "COMPANY_APP_URL": URL}, check=False).returncode
    if code not in (0, 1, 2, 3):
        crashed.append(f"worker {args[0]} exited with {code}")


def section(title: str) -> None:
    console.print(f"\n[bold]=== {title} ===[/]")


def records() -> None:
    for r in httpx.get(f"{URL}/api/invoices", timeout=5).json()["invoices"]:
        console.print(f"#{r['id']:<3} {r['vendor']:<18} {r['invoice_number']:<9} {r['amount']:>9} {r['currency']}"
                      f"  invoice {r['invoice_date']}  due {r['due_date'] or '-':<10}  {r['status']}")


def main(flags: list[str]) -> None:
    app = start_app()
    try:
        httpx.post(f"{URL}/admin/reset", timeout=5).raise_for_status()
        run = ("run", "--non-interactive", *flags)
        answer = ("answer", "--non-interactive", *flags, "last")

        section("1. Happy path")
        worker(*run, "Find the latest invoice from Acme Corp, extract amount and due date, enter it, confirm")

        section("2. Ambiguous vendor: 'Acme' matches two vendors, so the worker asks")
        worker(*run, "Process the latest invoice from Acme")
        worker(*answer, "Acme Industries")

        section("3. The app saves the invoice, then answers 500: read-back confirms it, nothing is written twice")
        httpx.post(f"{URL}/admin/faults", json={"op": "create", "mode": "commit_then_500"}, timeout=5).raise_for_status()
        worker(*run, "Please book the newest Globex Ltd invoice")

        section("4. Amount above the approval threshold: nothing is written until approved")
        worker(*run, "Process the latest invoice from Zenith Traders")
        worker(*answer, "approve")

        section("5. A second task type: mark the Acme Corp invoice as paid (every update needs approval)")
        worker(*run, "Mark the latest Acme Corp invoice as paid")
        worker(*answer, "approve")

        section("Records in the company app")
        records()

        section("Tasks")
        worker("status")

        if app is not None and sys.stdin.isatty():
            input(f"\nOpen {URL}/ in a browser to see the records; press Enter to stop the app. ")
    finally:
        stop_app(app)
    if crashed:
        sys.exit("demo: " + "; ".join(crashed))


if __name__ == "__main__":
    main(sys.argv[1:])
