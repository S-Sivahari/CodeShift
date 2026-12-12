from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import ValidationError

from codeshift_agents.state import (
    FileTask,
    Finding,
    Goal,
    Metrics,
    RunState,
    merge_by_id,
    sum_metrics,
)


def finding(id_: str, **kw: Any) -> Finding:
    return Finding(id=id_, file="a.py", span=(1, 2), kind="security", **kw)


def test_merge_by_id_updates_in_place_without_mutating_inputs() -> None:
    left = [finding("a"), finding("b")]
    out = merge_by_id(left, [finding("a", status="confirmed"), finding("c")])
    assert [(f.id, f.status) for f in out] == [
        ("a", "confirmed"),
        ("b", "candidate"),
        ("c", "candidate"),
    ]
    assert left[0].status == "candidate"


@given(st.lists(st.sampled_from("abcdef")), st.lists(st.sampled_from("abcdef")))
def test_merge_by_id_never_loses_or_duplicates(a: list[str], b: list[str]) -> None:
    ids = [f.id for f in merge_by_id([finding(i) for i in a], [finding(i) for i in b])]
    assert len(ids) == len(set(ids))
    assert set(ids) == set(a) | set(b)


def test_sum_metrics_covers_every_field() -> None:
    one = Metrics(**dict.fromkeys(Metrics.model_fields, 1))
    assert sum_metrics(one, one) == Metrics(**dict.fromkeys(Metrics.model_fields, 2))


def test_migrate_goal_requires_recipe() -> None:
    with pytest.raises(ValidationError, match="needs a recipe"):
        Goal(modes=frozenset({"migrate"}))
    Goal(modes=frozenset({"audit"}))


def test_twenty_parallel_workers_do_not_overwrite_each_other() -> None:
    paths = [f"m{i}.py" for i in range(20)]

    def worker(task: FileTask) -> dict[str, Any]:
        done = task.model_copy(update={"status": "verified"})
        return {"files": {task.path: done}, "metrics": Metrics(checks_passed=1)}

    g = StateGraph(RunState)
    g.add_node("worker", worker)
    g.add_conditional_edges(
        START, lambda s: [Send("worker", t) for t in s["files"].values()], ["worker"]
    )
    g.add_edge("worker", END)
    out = g.compile().invoke(
        {"files": {p: FileTask(path=p, batch=0) for p in paths}, "metrics": Metrics()}
    )
    assert {t.status for t in out["files"].values()} == {"verified"}
    assert set(out["files"]) == set(paths)
    assert out["metrics"].checks_passed == 20
