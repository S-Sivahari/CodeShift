from __future__ import annotations

import logging

import pytest
from pydantic import BaseModel

from codeshift_agents import state
from codeshift_agents.checkpoint import STATE_TYPES, serializer


def test_every_state_model_is_registered() -> None:
    models = {
        v
        for v in vars(state).values()
        if isinstance(v, type)
        and issubclass(v, BaseModel)
        and v.__module__ == state.__name__
        and not v.__name__.startswith("_")
    }
    assert models == set(STATE_TYPES)


@pytest.mark.parametrize(
    "value",
    [
        state.FileTask(path="a.py", batch=1, status="verified"),
        state.Finding(id="1", file="a.py", span=(1, 2), kind="bug"),
        state.Goal(modes=frozenset({"audit", "migrate"}), recipe="r"),
        state.RepoInfo(url="u", baseline=state.BaselineResult(passed=frozenset({"t"}))),
        state.Approval(batch=0, decision="approve", reviewer="r"),
        state.Metrics(cost_usd=0.5),
    ],
)
def test_state_round_trips_without_warnings(
    value: BaseModel, caplog: pytest.LogCaptureFixture
) -> None:
    serde = serializer()
    with caplog.at_level(logging.WARNING):
        assert serde.loads_typed(serde.dumps_typed(value)) == value
    assert caplog.records == []
