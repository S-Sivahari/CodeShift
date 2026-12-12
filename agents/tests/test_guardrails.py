from __future__ import annotations

import pytest
from pydantic import BaseModel

from codeshift_agents.guardrails import (
    Caps,
    OutputRejected,
    check_edit,
    needs_human_approval,
    structured,
)
from codeshift_agents.state import Metrics


def rules(path: str, before: str = "", after: str = "", is_fix: bool = True) -> list[str]:
    return [v.rule for v in check_edit(path, before, after, is_fix=is_fix)]


@pytest.mark.parametrize(
    "path", ["../x.py", "/etc/passwd", "a/../../x.py", "", "C:/x.py", "a\\..\\x.py", "a\0.py", "."]
)
def test_paths_outside_repo_are_blocked(path: str) -> None:
    assert rules(path) == ["outside_repo"]


@pytest.mark.parametrize("path", [".git/config", "sub/.git/hooks/pre-commit", ".env", ".env.prod"])
def test_protected_paths(path: str) -> None:
    assert rules(path) == ["protected_path"]


def test_ordinary_edits_pass() -> None:
    assert rules("src/a.py", "x = 1\n", "x = 2\n") == []
    assert rules(".env.example", "", "A=1") == []


def test_ci_secret_changes_are_blocked_but_other_ci_changes_pass() -> None:
    wf = ".github/workflows/ci.yml"
    assert rules(wf, "run: x", "run: x\nenv: ${{ secrets.KEY }}") == ["ci_secrets"]
    assert rules(wf, "k: ${{ secrets.A }}", "k: ${{ secrets.B }}") == ["ci_secrets"]
    assert rules(wf, "python: 3.11", "python: 3.12") == []


@pytest.mark.parametrize(
    "after",
    [
        "import requests\nrequests.get(u)\n",
        "import requests as r\nr.get(u)\n",
        "from urllib.request import urlopen as o\no(u)\n",
        "def f():\n    import socket\n    socket.socket()\n",
        "__import__('requests').get(u)\n",
        "import importlib\nimportlib.import_module(name)\n",
    ],
)
def test_new_network_calls_are_blocked_in_fixes(after: str) -> None:
    assert rules("a.py", "x = 1\n", after) == ["new_network_call"]
    assert rules("a.py", "x = 1\n", after, is_fix=False) == []


def test_existing_network_call_is_not_new_but_a_second_one_is() -> None:
    src = "import requests\nrequests.get(u)\n"
    assert rules("a.py", src, src + "x = 1\n") == []
    assert rules("a.py", src, src + "requests.get(v)\n") == ["new_network_call"]


def test_unparseable_fix_is_blocked() -> None:
    assert rules("a.py", "x = 1", "def (") == ["unparseable"]


@pytest.mark.parametrize(
    ("path", "source", "expected"),
    [
        ("app/auth/views.py", "", True),
        ("a.py", "def check_password(): ...", True),
        ("a.py", "class JwtAuth: ...", True),
        ("a.py", "author = book.author", False),
        ("a.py", "def total(items): ...", False),
    ],
)
def test_sensitive_code_detection(path: str, source: str, expected: bool) -> None:
    assert needs_human_approval(path, source) is expected


def test_caps() -> None:
    caps = Caps(max_tokens=10, max_cost_usd=1, max_sandbox_seconds=5)
    assert caps.exceeded(Metrics(input_tokens=4, output_tokens=5)) is None
    assert caps.exceeded(Metrics(input_tokens=5, output_tokens=5)) == "tokens"
    assert caps.exceeded(Metrics(cost_usd=1)) == "cost"
    assert caps.exceeded(Metrics(sandbox_seconds=6)) == "sandbox_seconds"


class Answer(BaseModel):
    n: int


async def test_structured_retries_once_with_feedback() -> None:
    seen: list[str | None] = []

    async def call(feedback: str | None) -> object:
        seen.append(feedback)
        return '{"n": "no"}' if len(seen) == 1 else {"n": 3}

    assert (await structured(call, Answer)).n == 3
    assert seen[0] is None
    assert seen[1] is not None and "valid integer" in seen[1]


async def test_structured_gives_up_after_two_attempts() -> None:
    calls = 0

    async def call(_: str | None) -> object:
        nonlocal calls
        calls += 1
        return "not json"

    with pytest.raises(OutputRejected):
        await structured(call, Answer)
    assert calls == 2
