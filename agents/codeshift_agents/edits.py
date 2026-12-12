"""Search-and-replace hunks: the only form in which a model may change code."""

from __future__ import annotations

import difflib

from pydantic import BaseModel, ConfigDict, Field


class Hunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    search: str = Field(min_length=1, description="Exact text that occurs once in the file")
    replace: str


class Edit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hunks: list[Hunk] = Field(min_length=1)


class HunkError(ValueError):
    """A hunk does not identify exactly one place in the file."""


def apply_hunks(code: str, hunks: list[Hunk]) -> str:
    """Apply hunks in order, all or nothing."""
    for number, hunk in enumerate(hunks, 1):
        first = code.find(hunk.search)
        if first < 0:
            raise HunkError(f"hunk {number}: search text not found")
        if code.find(hunk.search, first + 1) >= 0:
            raise HunkError(f"hunk {number}: search text is not unique; include more context")
        code = code[:first] + hunk.replace + code[first + len(hunk.search) :]
    return code


def unified_diff(path: str, before: str, after: str) -> str:
    lines: list[str] = []
    for line in difflib.unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True), f"a/{path}", f"b/{path}"
    ):
        lines.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    return "".join(lines)
