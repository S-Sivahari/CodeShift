"""Deterministic guardrails: run caps, edit policy and schema-checked LLM output.

Nothing here asks a model for permission. The edit policy is defence in depth; the MCP
server independently enforces the repository boundary (including symlinks, which cannot be
checked lexically here).
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from collections.abc import Awaitable, Callable
from pathlib import PurePosixPath
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError

from codeshift_agents.state import Metrics

T = TypeVar("T", bound=BaseModel)


class Caps(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_tokens: int = 2_000_000
    max_cost_usd: float = 10.0
    max_sandbox_seconds: float = 3600.0

    def exceeded(self, used: Metrics) -> str | None:
        """Name the first cap that has been reached, or None while work may continue."""
        if used.input_tokens + used.output_tokens >= self.max_tokens:
            return "tokens"
        if used.cost_usd >= self.max_cost_usd:
            return "cost"
        if used.sandbox_seconds >= self.max_sandbox_seconds:
            return "sandbox_seconds"
        return None


class Violation(BaseModel):
    rule: Literal["outside_repo", "protected_path", "ci_secrets", "new_network_call", "unparseable"]
    detail: str


_NETWORK_MODULES = (
    "aiohttp",
    "ftplib",
    "http.client",
    "httpx",
    "paramiko",
    "requests",
    "smtplib",
    "socket",
    "telnetlib",
    "urllib.request",
    "urllib3",
    "websockets",
)
_CI_PREFIXES = (".github/workflows/", ".github/actions/", ".circleci/")
_CI_FILES = {".gitlab-ci.yml", "azure-pipelines.yml", "bitbucket-pipelines.yml", "jenkinsfile"}
_SECRET_REF = re.compile(r"secret|token|password|credential|api[_-]?key", re.IGNORECASE)
_SENSITIVE_WORDS = frozenset(
    "auth authn authz authenticate authentication authorization authorize login logout password "
    "passwd oauth jwt session permission permissions payment payments billing checkout charge "
    "refund stripe paypal crypto cryptography cipher encrypt decrypt hmac signature".split()
)
_WORD = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])")


def _normalise(path: str) -> PurePosixPath | None:
    """Return a clean repo-relative path, or None if it could leave the repository."""
    if not path or "\0" in path or "\\" in path or re.match(r"^[A-Za-z]:", path):
        return None
    p = PurePosixPath(path)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        return None
    return p


def _is_network(name: str) -> bool:
    return any(name == m or name.startswith(m + ".") for m in _NETWORK_MODULES)


def _network_uses(source: str) -> Counter[str]:
    """Count network imports and calls, resolving import aliases.

    Calls on an already constructed client (``self.client.get()``) are not visible without
    type information; constructing or importing that client is.
    """
    aliases: dict[str, str] = {}
    uses: Counter[str] = Counter()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                aliases[a.asname or a.name.split(".")[0]] = (
                    a.name if a.asname else a.name.split(".")[0]
                )
                if _is_network(a.name):
                    uses[f"import {a.name}"] += 1
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for a in node.names:
                full = f"{node.module}.{a.name}"
                aliases[a.asname or a.name] = full
                if _is_network(full):
                    uses[f"import {full}"] += 1
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        parts: list[str] = []
        target: ast.expr = node.func
        while isinstance(target, ast.Attribute):
            parts.append(target.attr)
            target = target.value
        if not isinstance(target, ast.Name):
            continue
        name = ".".join([aliases.get(target.id, target.id), *reversed(parts)])
        if target.id in aliases and _is_network(name):
            uses[name] += 1
        elif name in {"__import__", "importlib.import_module"}:
            arg = node.args[0] if node.args else None
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                if _is_network(arg.value):
                    uses[f"dynamic import {arg.value}"] += 1
            else:
                uses["dynamic import <computed>"] += 1
    return uses


def check_edit(path: str, before: str, after: str, *, is_fix: bool) -> list[Violation]:
    """Return every policy rule an edit breaks. An empty list means it may proceed."""
    clean = _normalise(path)
    if clean is None:
        return [Violation(rule="outside_repo", detail=path)]

    found: list[Violation] = []
    lowered = str(clean).lower()
    name = clean.name.lower()
    if (
        ".git" in (part.lower() for part in clean.parts)
        or name == ".env"
        or (
            name.startswith(".env.")
            and name not in {".env.example", ".env.sample", ".env.template"}
        )
    ):
        found.append(Violation(rule="protected_path", detail=str(clean)))

    if lowered.startswith(_CI_PREFIXES) or name in _CI_FILES:
        old = Counter(ln.strip() for ln in before.splitlines() if _SECRET_REF.search(ln))
        new = Counter(ln.strip() for ln in after.splitlines() if _SECRET_REF.search(ln))
        if old != new:
            found.append(Violation(rule="ci_secrets", detail=str(clean)))

    if is_fix and clean.suffix == ".py":
        try:
            after_uses = _network_uses(after)
        except (SyntaxError, ValueError) as exc:
            return [*found, Violation(rule="unparseable", detail=str(exc))]
        try:
            before_uses = _network_uses(before)
        except (SyntaxError, ValueError):
            before_uses = Counter()
        added = after_uses - before_uses
        if added:
            found.append(Violation(rule="new_network_call", detail=", ".join(sorted(added))))
    return found


def needs_human_approval(path: str, *sources: str) -> bool:
    """True when an edit touches authentication, payment or crypto code.

    Matches whole words inside identifiers, so ``check_password`` and ``JwtAuth`` match but
    ``author`` does not. It deliberately over-matches: the cost is one extra review.
    """
    return any(
        word.lower() in _SENSITIVE_WORDS
        for text in (path, *sources)
        for word in _WORD.findall(text)
    )


class OutputRejected(Exception):
    """The model failed its schema twice; the caller must route to ``needs_human``."""


async def structured(call: Callable[[str | None], Awaitable[object]], schema: type[T]) -> T:
    """Validate model output, retrying once with the validation error as feedback."""
    feedback: str | None = None
    for _ in range(2):
        raw = await call(feedback)
        try:
            if isinstance(raw, str | bytes):
                return schema.model_validate_json(raw)
            return schema.model_validate(raw)
        except ValidationError as exc:
            feedback = str(exc)
    raise OutputRejected(feedback)
