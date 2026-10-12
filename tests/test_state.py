from worker.agent.state import RunStore, compact
from worker.schemas import TaskState


def _state(store, request="do it"):
    return TaskState(task_id=store.new_task_id(), request=request, created_at="now")


def test_save_load_roundtrip_is_atomic(tmp_path):
    store = RunStore(tmp_path)
    s = _state(store)
    s.facts["invoice"] = {"amount": "4250.00"}
    store.save(s)
    assert store.load(s.task_id) == s
    assert not list((tmp_path / s.task_id).glob("*.tmp"))


def test_resolve_last_exact_and_ambiguous_prefix(tmp_path):
    import pytest

    store = RunStore(tmp_path)
    a, b = _state(store), _state(store)
    a.task_id, b.task_id = "20261013-101010-aaaa", "20261013-101010-ffff"
    store.save(a)
    store.save(b)
    assert store.resolve("last") == b.task_id
    assert store.resolve(a.task_id) == a.task_id
    with pytest.raises(KeyError):
        store.resolve("20261013")


def test_trace_redacts_secrets_and_truncates(tmp_path):
    store = RunStore(tmp_path)
    s = _state(store)
    store.trace(s.task_id).emit("x", api_key="sk-123", text="a" * 1000, items=list(range(100)))
    rec = store.read_trace(s.task_id)[0]
    assert rec["api_key"] == "***"
    assert len(rec["text"]) < 400 and rec["text"].endswith("chars)")
    assert len(rec["items"]) == 26


def test_compact_handles_nested_models():
    s = TaskState(task_id="t", request="r", created_at="c")
    assert compact({"state": s})["state"]["task_id"] == "t"
