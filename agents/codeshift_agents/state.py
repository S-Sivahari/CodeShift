"""Typed run state and the reducers that make parallel branches safe.

Parallel ``Send`` workers return partial updates to the same state keys. Each reducer
must therefore be pure (never mutate its inputs) and must not lose a sibling's update.
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict, Field, model_validator

FindingKind = Literal["security", "bug", "deprecation"]
Verdict = Literal["real", "false_positive", "unsure"]
FindingStatus = Literal["candidate", "likely", "confirmed", "fixed", "dismissed"]
FileStatus = Literal["pending", "rewritten", "verified", "failed", "needs_human"]
Mode = Literal["audit", "migrate"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Finding(_Model):
    id: str
    file: str
    span: tuple[int, int]
    cwe: str | None = None
    kind: FindingKind
    model_score: float = Field(default=0.0, ge=0.0, le=1.0)
    verdict: Verdict | None = None
    status: FindingStatus = "candidate"
    proof_test: str | None = None
    patch: str | None = None


class FileTask(_Model):
    path: str
    batch: int = Field(ge=0)
    risk: float = Field(default=0.0, ge=0.0, le=1.0)
    status: FileStatus = "pending"
    attempts: int = Field(default=0, ge=0)
    diff: str | None = None
    last_error: str | None = None


class BaselineResult(_Model):
    passed: frozenset[str] = frozenset()
    failed: frozenset[str] = frozenset()
    coverage: dict[str, float] = Field(default_factory=dict)
    duration_s: float = 0.0


class RepoInfo(_Model):
    url: str
    branch: str = "main"
    sandbox_id: str | None = None
    baseline: BaselineResult | None = None


class Goal(_Model):
    modes: frozenset[Mode] = Field(min_length=1)
    recipe: str | None = None

    @model_validator(mode="after")
    def _migrate_needs_recipe(self) -> Goal:
        if "migrate" in self.modes and not self.recipe:
            raise ValueError("a migrate goal needs a recipe")
        return self


class Approval(_Model):
    batch: int
    decision: Literal["approve", "edit", "reject"]
    reviewer: str
    edits: dict[str, str] = Field(default_factory=dict)


class Metrics(_Model):
    """Additive counters. Nodes return only the delta they caused."""

    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    sandbox_seconds: float = 0.0
    checks_passed: int = 0
    checks_failed: int = 0


def merge_by_id(left: list[Finding], right: list[Finding]) -> list[Finding]:
    """Upsert findings by id, keeping first-seen order."""
    merged = {f.id: f for f in left}
    merged.update({f.id: f for f in right})
    return list(merged.values())


def merge_dicts(left: dict[str, FileTask], right: dict[str, FileTask]) -> dict[str, FileTask]:
    """Union of file tasks; the newer write wins for the same path."""
    return {**left, **right}


def sum_metrics(left: Metrics, right: Metrics) -> Metrics:
    return Metrics(**{k: getattr(left, k) + getattr(right, k) for k in Metrics.model_fields})


class RunState(TypedDict):
    run_id: str
    repo: RepoInfo
    goal: Goal
    findings: Annotated[list[Finding], merge_by_id]
    plan: list[list[str]]
    files: Annotated[dict[str, FileTask], merge_dicts]
    approvals: Annotated[list[Approval], operator.add]
    metrics: Annotated[Metrics, sum_metrics]
    messages: Annotated[list[AnyMessage], add_messages]
