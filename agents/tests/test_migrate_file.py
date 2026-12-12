from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from codeshift_agents.checkpoint import serializer
from codeshift_agents.edits import Hunk, HunkError, apply_hunks, unified_diff
from codeshift_agents.graph.migrate_file import (
    CheckResult,
    Deps,
    RewriteRequest,
    build_migrate_file,
)
from codeshift_agents.guardrails import Caps
from codeshift_agents.recipes import load_recipe
from codeshift_agents.state import FileTask, Metrics

RECIPE = load_recipe("pydantic_v1_to_v2")
EASY = "from pydantic import BaseModel\nclass A(BaseModel):\n    x: int\nd = A(x=1).dict()\n"
HARD = "def f(x):\n    return x.dict()\n"
FIX = {"hunks": [{"search": "x.dict()", "replace": "x.model_dump()"}]}
PASS, FAIL = CheckResult(True, sandbox_seconds=2), CheckResult(False, "tests", "boom", 2)


class FakeWorkspace:
    def __init__(self, code: str, checks: list[CheckResult | Exception]) -> None:
        self.files = {"a.py": code}
        self.checks = checks

    async def read(self, path: str) -> str:
        return self.files[path]

    async def write(self, path: str, content: str) -> None:
        self.files[path] = content

    async def context(self, path: str) -> str:
        return "ctx"

    async def verify(self, path: str) -> CheckResult:
        result = self.checks.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class FakeModel:
    def __init__(self, *answers: object) -> None:
        self.answers = list(answers)
        self.requests: list[RewriteRequest] = []

    async def __call__(self, request: RewriteRequest) -> tuple[object, Metrics]:
        self.requests.append(request)
        return self.answers.pop(0), Metrics(input_tokens=10, output_tokens=5, cost_usd=0.01)


def start(path: str = "a.py", spent: Metrics | None = None) -> Any:
    return {"task": FileTask(path=path, batch=0), "spent": spent or Metrics()}


async def migrate(
    ws: FakeWorkspace, model: FakeModel, caps: Caps | None = None, path: str = "a.py"
) -> tuple[FileTask, Metrics]:
    graph = build_migrate_file(Deps(ws, model, RECIPE, caps or Caps()))
    out = await graph.ainvoke(start(path))
    return out["files"][path], out["metrics"]


async def test_mechanical_file_needs_no_model_call() -> None:
    ws, model = FakeWorkspace(EASY, [PASS]), FakeModel()
    task, metrics = await migrate(ws, model)
    assert (task.status, task.attempts, task.last_error) == ("verified", 0, None)
    assert "model_dump()" in ws.files["a.py"]
    assert task.diff is not None and "+d = A(x=1).model_dump()" in task.diff
    assert model.requests == []
    assert metrics == Metrics(checks_passed=1, sandbox_seconds=2)


async def test_open_issue_goes_to_small_model_with_the_reason() -> None:
    ws, model = FakeWorkspace(HARD, [PASS]), FakeModel(FIX)
    task, metrics = await migrate(ws, model)
    assert task.status == "verified" and "x.model_dump()" in ws.files["a.py"]
    assert [r.tier for r in model.requests] == ["small"]
    assert "line 2: .dict()" in model.requests[0].issues[0]
    assert metrics.input_tokens == 10


async def test_repair_uses_large_model_with_error_and_diff() -> None:
    back = {"hunks": [{"search": "x.model_dump()", "replace": "x.model_dump(mode='json')"}]}
    ws, model = FakeWorkspace(HARD, [FAIL, PASS]), FakeModel(FIX, back)
    task, metrics = await migrate(ws, model)
    assert (task.status, task.attempts) == ("verified", 1)
    repair = model.requests[1]
    assert (repair.tier, repair.error, repair.original) == ("large", "tests: boom", HARD)
    assert repair.diff is not None and "+    return x.model_dump()" in repair.diff
    assert (metrics.checks_passed, metrics.checks_failed) == (1, 1)


async def test_three_failed_repairs_restore_the_file() -> None:
    edits = [{"hunks": [{"search": "def f", "replace": "def  f"}]}, FIX]
    edits.append({"hunks": [{"search": "def  f", "replace": "def f"}]})
    ws, model = FakeWorkspace(HARD, [FAIL] * 4), FakeModel(FIX, edits[0], edits[2], edits[0])
    task, metrics = await migrate(ws, model)
    assert (task.status, task.attempts, task.last_error) == ("needs_human", 3, "tests: boom")
    assert ws.files["a.py"] == HARD
    assert task.diff is not None and metrics.checks_failed == 4


async def test_hunks_that_do_not_apply_consume_the_repair_budget() -> None:
    bad = {"hunks": [{"search": "nope", "replace": ""}]}
    ws, model = FakeWorkspace(HARD, []), FakeModel(bad, bad, bad, bad)
    task, _ = await migrate(ws, model)
    assert (task.status, task.attempts) == ("needs_human", 3)
    assert model.requests[1].error == "edit: hunk 1: search text not found"


async def test_malformed_output_retries_once_then_escalates() -> None:
    ws, model = FakeWorkspace(HARD, []), FakeModel("garbage", {"hunks": []})
    task, metrics = await migrate(ws, model)
    assert task.status == "needs_human" and "model output rejected" in (task.last_error or "")
    assert model.requests[1].feedback is not None
    assert metrics.input_tokens == 20  # rejected calls are still paid for


async def test_caps_stop_work_before_the_next_model_call() -> None:
    ws, model = FakeWorkspace(HARD, [FAIL]), FakeModel(FIX)
    task, _ = await migrate(ws, model, Caps(max_tokens=15))
    assert task.status == "needs_human" and "run cap reached: tokens" in (task.last_error or "")
    assert len(model.requests) == 1 and ws.files["a.py"] == HARD


@pytest.mark.parametrize("path", ["../a.py", "/a.py", ".git/hooks/x.py"])
async def test_forbidden_paths_are_never_read(path: str) -> None:
    task, _ = await migrate(FakeWorkspace(HARD, []), FakeModel(), path=path)
    assert task.status == "needs_human" and (task.last_error or "").startswith("policy")


async def test_unparseable_source_escalates() -> None:
    task, _ = await migrate(FakeWorkspace("def (", []), FakeModel())
    assert task.status == "needs_human" and (task.last_error or "").startswith("parse")


async def test_crash_resumes_from_checkpoint_without_paying_twice() -> None:
    ws, model = FakeWorkspace(HARD, [RuntimeError("sandbox died"), PASS]), FakeModel(FIX)
    graph = build_migrate_file(Deps(ws, model, RECIPE), InMemorySaver(serde=serializer()))
    config: Any = {"configurable": {"thread_id": "run-1"}}
    with pytest.raises(RuntimeError, match="sandbox died"):
        await graph.ainvoke(start(), config, durability="sync")
    out = await graph.ainvoke(None, config, durability="sync")
    assert out["files"]["a.py"].status == "verified"
    assert len(model.requests) == 1


async def test_status_events_stream_in_order() -> None:
    graph = build_migrate_file(
        Deps(
            FakeWorkspace(HARD, [FAIL] * 2 + [PASS]),
            FakeModel(
                FIX,
                {"hunks": [{"search": "def f", "replace": "def  f"}]},
                {"hunks": [{"search": "def  f", "replace": "def f"}]},
            ),
            RECIPE,
        )
    )
    events = [e["status"] async for e in graph.astream(start(), stream_mode="custom")]
    assert events == ["rewriting", "repairing", "repairing", "verified"]


def test_hunks_must_match_exactly_once() -> None:
    assert apply_hunks("a b", [Hunk(search="b", replace="c"), Hunk(search="c", replace="d")]) == (
        "a d"
    )
    with pytest.raises(HunkError, match="not found"):
        apply_hunks("a", [Hunk(search="z", replace="")])
    with pytest.raises(HunkError, match="not unique"):
        apply_hunks("aaa", [Hunk(search="aa", replace="")])


def test_diff_marks_missing_final_newline() -> None:
    assert unified_diff("a", "x", "y\n").count("\\ No newline at end of file") == 1
