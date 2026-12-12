"""Checkpoint serialization limited to the types that run state actually contains."""

from __future__ import annotations

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from codeshift_agents import state

STATE_TYPES = (
    state.Approval,
    state.BaselineResult,
    state.FileTask,
    state.Finding,
    state.Goal,
    state.Metrics,
    state.RepoInfo,
)


def serializer() -> JsonPlusSerializer:
    """Pass this as ``serde`` to every checkpointer, in tests and in production."""
    return JsonPlusSerializer(
        allowed_msgpack_modules=[(t.__module__, t.__name__) for t in STATE_TYPES]
    )
