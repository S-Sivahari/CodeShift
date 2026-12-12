"""Per-file migration subgraph.

codemod -> rewrite (only if the codemod left open issues) -> verify <-> repair
        -> done | needs_human

A file leaves this graph either verified or restored to its original content.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, Protocol, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from libcst import ParserSyntaxError

from codeshift_agents.edits import Edit, HunkError, apply_hunks, unified_diff
from codeshift_agents.guardrails import Caps, OutputRejected, check_edit, structured
from codeshift_agents.recipes import Recipe
from codeshift_agents.state import FileTask, Metrics, merge_dicts, sum_metrics

MAX_REPAIRS = 3


@dataclass(frozen=True)
class CheckResult:
    ok: bool
    check: str = ""
    output: str = ""
    sandbox_seconds: float = 0.0


class Workspace(Protocol):
    """Access to the repository. The MCP client is the production implementation."""

    async def read(self, path: str) -> str: ...
    async def write(self, path: str, content: str) -> None: ...
    async def context(self, path: str) -> str: ...
    async def verify(self, path: str) -> CheckResult: ...


@dataclass(frozen=True)
class RewriteRequest:
    tier: Literal["small", "large"]
    path: str
    code: str
    original: str
    context: str
    recipe: Recipe
    issues: list[str]
    error: str | None = None
    diff: str | None = None
    feedback: str | None = None
    """Why the previous answer to this same request failed its schema."""


Rewriter = Callable[[RewriteRequest], Awaitable[tuple[object, Metrics]]]
"""Returns the raw model answer (validated here, as an ``Edit``) and what it cost."""


@dataclass(frozen=True)
class Deps:
    workspace: Workspace
    rewriter: Rewriter
    recipe: Recipe
    caps: Caps = field(default_factory=Caps)
    known_models: frozenset[str] = frozenset()


class FileInput(TypedDict):
    task: FileTask
    spent: Metrics
    """What the run had already used when this worker started."""


class FileOutput(TypedDict):
    files: Annotated[dict[str, FileTask], merge_dicts]
    metrics: Annotated[Metrics, sum_metrics]


class FileState(FileInput, FileOutput):
    original: str
    code: str
    issues: list[str]
    error: str | None


def build_migrate_file(
    deps: Deps, checkpointer: BaseCheckpointSaver[Any] | None = None
) -> CompiledStateGraph[FileState, None, FileInput, FileOutput]:
    ws = deps.workspace

    def emit(path: str, status: str, **extra: object) -> None:
        get_stream_writer()({"type": "file_status", "path": path, "status": status, **extra})

    def blocked(path: str, before: str, after: str) -> str | None:
        found = check_edit(path, before, after, is_fix=False)
        return "; ".join(f"policy {v.rule}: {v.detail}" for v in found) or None

    async def codemod(state: FileState) -> Command[Literal["rewrite", "verify", "needs_human"]]:
        path = state["task"].path
        if problem := blocked(path, "", ""):
            return Command(goto="needs_human", update={"error": problem})
        emit(path, "rewriting")
        original = await ws.read(path)
        update: dict[str, Any] = {"original": original, "code": original, "issues": []}
        try:
            result = deps.recipe.codemod(original, deps.known_models)
        except ParserSyntaxError as exc:
            return Command(goto="needs_human", update={**update, "error": f"parse: {exc}"})
        if problem := blocked(path, original, result.code):
            return Command(goto="needs_human", update={**update, "error": problem})
        if result.changed:
            await ws.write(path, result.code)
        update["code"] = result.code
        update["issues"] = [f"line {i.line}: {i.symbol}: {i.reason}" for i in result.unresolved]
        return Command(goto="rewrite" if result.unresolved else "verify", update=update)

    async def ask(state: FileState, tier: Literal["small", "large"], error: str | None) -> Any:
        """One model edit. Returns the state update and the next node."""
        path, code, original = state["task"].path, state["code"], state["original"]
        cost = Metrics()
        context = await ws.context(path)

        async def call(feedback: str | None) -> object:
            nonlocal cost
            raw, used = await deps.rewriter(
                RewriteRequest(
                    tier=tier,
                    path=path,
                    code=code,
                    original=original,
                    context=context,
                    recipe=deps.recipe,
                    issues=state["issues"],
                    error=error,
                    diff=unified_diff(path, original, code) if error else None,
                    feedback=feedback,
                )
            )
            cost = sum_metrics(cost, used)
            return raw

        try:
            edit = await structured(call, Edit)
        except OutputRejected as exc:
            return {"metrics": cost, "error": f"model output rejected: {exc}"}, "needs_human"
        try:
            new = apply_hunks(code, edit.hunks)
        except HunkError as exc:
            return {"metrics": cost, "error": f"edit: {exc}"}, "retry"
        if problem := blocked(path, code, new):
            return {"metrics": cost, "error": problem}, "needs_human"
        await ws.write(path, new)
        return {"metrics": cost, "code": new, "error": None}, "verify"

    def out_of_budget(state: FileState) -> str | None:
        return deps.caps.exceeded(sum_metrics(state["spent"], state["metrics"]))

    def after_failure(state: FileState) -> Literal["repair", "needs_human"]:
        return "repair" if state["task"].attempts < MAX_REPAIRS else "needs_human"

    async def rewrite(state: FileState) -> Command[Literal["verify", "repair", "needs_human"]]:
        if cap := out_of_budget(state):
            return Command(goto="needs_human", update={"error": f"run cap reached: {cap}"})
        update, target = await ask(state, "small", None)
        return Command(goto=after_failure(state) if target == "retry" else target, update=update)

    async def verify(state: FileState) -> Command[Literal["done", "repair", "needs_human"]]:
        result = await ws.verify(state["task"].path)
        used = Metrics(
            sandbox_seconds=result.sandbox_seconds,
            checks_passed=int(result.ok),
            checks_failed=int(not result.ok),
        )
        if result.ok:
            return Command(goto="done", update={"metrics": used, "error": None})
        error = f"{result.check}: {result.output}"
        return Command(goto=after_failure(state), update={"metrics": used, "error": error})

    async def repair(state: FileState) -> Command[Literal["verify", "repair", "needs_human"]]:
        if cap := out_of_budget(state):
            error = f"run cap reached: {cap}; last error: {state['error']}"
            return Command(goto="needs_human", update={"error": error})
        task = state["task"].model_copy(update={"attempts": state["task"].attempts + 1})
        emit(task.path, "repairing", attempt=task.attempts)
        update, target = await ask(state, "large", state["error"])
        if target == "retry":
            target = "repair" if task.attempts < MAX_REPAIRS else "needs_human"
        return Command(goto=target, update={**update, "task": task})

    def finish(state: FileState, status: Literal["verified", "needs_human"]) -> dict[str, Any]:
        task = state["task"]
        before, after = state.get("original", ""), state.get("code", "")
        done = task.model_copy(
            update={
                "status": status,
                "diff": unified_diff(task.path, before, after) or None,
                "last_error": state.get("error"),
            }
        )
        emit(task.path, status)
        return {"task": done, "files": {task.path: done}}

    async def done(state: FileState) -> dict[str, Any]:
        return finish(state, "verified")

    async def needs_human(state: FileState) -> dict[str, Any]:
        # The diff keeps what was tried; the working tree goes back to the original.
        if "original" in state and state["code"] != state["original"]:
            await ws.write(state["task"].path, state["original"])
        return finish(state, "needs_human")

    graph = StateGraph(FileState, input_schema=FileInput, output_schema=FileOutput)
    graph.add_node("codemod", codemod)
    graph.add_node("rewrite", rewrite)
    graph.add_node("verify", verify)
    graph.add_node("repair", repair)
    graph.add_node("done", done)
    graph.add_node("needs_human", needs_human)
    graph.add_edge(START, "codemod")
    graph.add_edge("done", END)
    graph.add_edge("needs_human", END)
    return graph.compile(checkpointer=checkpointer)
