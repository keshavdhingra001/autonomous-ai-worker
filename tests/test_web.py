"""The web page's API: the same tasks, questions and approvals as the CLI, run in background threads."""

import threading

import pytest
from fastapi.testclient import TestClient

from worker.agent.executor import Worker
from worker.web import create_app, markdown_html

HAPPY = "Find the latest invoice from Acme Corp, extract amount and due date, enter it, confirm"


@pytest.fixture
def web(cfg):
    app = create_app(cfg)
    with TestClient(app, base_url="http://127.0.0.1:8800") as client:
        client.runner = app.state.runner
        yield client


def run(web, request, **extra):
    r = web.post("/api/tasks", json={"request": request, **extra})
    assert r.status_code == 202, r.text
    return settle(web, r.json()["task_id"])


def settle(web, task_id):
    web.runner.wait(task_id, timeout=30)
    detail = web.get(f"/api/tasks/{task_id}").json()
    assert not detail["running"]
    return detail


def answer(web, task, label):
    number = task["pending"]["options"].index(label) + 1
    r = web.post(f"/api/tasks/{task['task_id']}/answer", json={"answer": str(number)})
    assert r.status_code == 202, r.text
    return settle(web, task["task_id"])


def test_page_and_overview(web):
    assert "<title>AI Worker</title>" in web.get("/").text
    overview = web.get("/api/overview").json()
    assert overview["providers"] == [] and overview["prefer"] == "cloud" and overview["planning"] == "template"


def test_task_runs_and_reports(web, app_server):
    task = run(web, HAPPY)
    assert task["status"] == "SUCCESS" and "record #1" in task["reason"]
    assert [s["status"] for s in task["steps"]] == ["done"] * 4
    assert any(line.startswith("  ✓ s4 #1: created") for line in task["lines"])
    assert "<table>" in task["report_html"] and "SUCCESS" in task["report_html"]
    assert [t["task_id"] for t in web.get("/api/tasks").json()] == [task["task_id"]]
    assert any(e["event"] == "finished" for e in web.get(f"/api/tasks/{task['task_id']}/trace").json())
    assert app_server.invoices()[0]["invoice_number"] == "INV-1057"


def test_question_answered_from_the_page(web, app_server):
    task = run(web, "Process the latest invoice from Acme")
    assert task["status"] == "NEEDS_INPUT" and task["pending"]["kind"] == "choice"
    assert {"Acme Corp", "Acme Industries"} <= set(task["pending"]["options"])
    task = answer(web, task, "Acme Industries")
    assert task["status"] == "SUCCESS" and app_server.invoices()[0]["invoice_number"] == "AI-7781"


def test_denied_approval_writes_nothing(web, app_server):
    task = run(web, "Process the latest invoice from Zenith Traders")
    assert task["pending"]["kind"] == "approval" and task["pending"]["options"][:2] == ["Approve", "Deny"]
    task = answer(web, task, "Deny")
    assert task["status"] == "FAILED" and "approval denied" in task["reason"]
    assert app_server.invoices() == []


def test_bad_requests_are_refused_with_a_reason(web, app_server):
    assert web.post("/api/tasks", json={"request": "   "}).status_code == 400
    assert web.get("/api/tasks/nope").status_code == 404
    done = run(web, HAPPY)
    r = web.post(f"/api/tasks/{done['task_id']}/answer", json={"answer": "1"})
    assert r.status_code == 400 and "not waiting for input" in r.json()["detail"]
    assert web.post(f"/api/tasks/{done['task_id']}/resume").status_code == 400
    waiting = run(web, "Process the latest invoice from Acme")
    r = web.post(f"/api/tasks/{waiting['task_id']}/answer", json={"answer": "maybe"})
    assert r.status_code == 400 and "does not match an option" in r.json()["detail"]


def test_a_task_runs_in_one_thread_at_a_time(web, app_server):
    waiting = run(web, "Process the latest invoice from Acme")
    release = threading.Event()
    web.runner.launch(waiting["task_id"], release.wait)
    try:
        r = web.post(f"/api/tasks/{waiting['task_id']}/answer", json={"answer": "1"})
        assert r.status_code == 409
        assert web.get(f"/api/tasks/{waiting['task_id']}").json()["running"] is True
    finally:
        release.set()
        web.runner.wait(waiting["task_id"], timeout=5)


def test_interrupted_task_resumes(web, cfg, app_server):
    state = Worker(cfg).create(HAPPY)  # saved, never run: what a stopped server leaves behind
    assert web.get(f"/api/tasks/{state.task_id}").json()["status"] is None
    assert web.post(f"/api/tasks/{state.task_id}/resume").status_code == 202
    assert settle(web, state.task_id)["status"] == "SUCCESS"


def test_rules_only_tasks_make_no_model_calls(cfg, app_server):
    class Exploding:
        providers = []

        def session(self, *args):
            raise AssertionError("a rules-only task asked for a model session")

    app = create_app(cfg, llm=Exploding())
    with TestClient(app, base_url="http://127.0.0.1:8800") as client:
        client.runner = app.state.runner
        task = run(client, HAPPY, rules_only=True)
    assert task["status"] == "SUCCESS" and task["rules_only"]


def test_other_hosts_are_refused(cfg):
    with TestClient(create_app(cfg), base_url="http://attacker.example") as client:
        assert client.get("/api/tasks").status_code == 400


def test_report_markdown_is_escaped():
    out = markdown_html("# Task <b>x</b>\n\n**Request:** <script>alert(1)</script>\n\n"
                        "| a | b |\n|---|---|\n| `c` | <i>d</i> |\n\n- one\n- two")
    assert "<script>" not in out and "&lt;script&gt;" in out and "&lt;i&gt;d&lt;/i&gt;" in out
    assert "<h3>Task &lt;b&gt;x&lt;/b&gt;</h3>" in out and "<strong>Request:</strong>" in out
    assert "<th>a</th>" in out and "<td><code>c</code></td>" in out and "<ul><li>one</li><li>two</li></ul>" in out
