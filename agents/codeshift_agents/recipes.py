"""Load migration recipes: a declarative ``recipe.yaml`` plus a ``codemod.py`` module."""

from __future__ import annotations

import importlib.util
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "recipes"


@dataclass(frozen=True)
class Issue:
    """Something in the code after codemods that a tool could not settle on its own."""

    line: int
    symbol: str
    reason: str


@dataclass(frozen=True)
class CodemodResult:
    code: str
    changed: bool
    unresolved: list[Issue] = field(default_factory=list)
    """Needs the rewriter model. Empty means the file is fully migrated."""
    notes: list[Issue] = field(default_factory=list)
    """Worth a reviewer's attention, but not a reason to spend an LLM call."""


Codemod = Callable[[str, frozenset[str]], CodemodResult]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ApiChange(_Strict):
    old: str
    new: str
    notes: str = ""


class VerificationStep(_Strict):
    name: str
    command: list[str]


class Example(_Strict):
    title: str
    before: str
    after: str


class RecipeSpec(_Strict):
    name: str
    title: str
    language: str
    api_map: list[ApiChange]
    judgement_notes: list[str] = []
    verification: list[VerificationStep] = []
    examples: list[Example] = []


@dataclass(frozen=True)
class Recipe:
    spec: RecipeSpec
    codemod: Codemod


def load_recipe(name: str, root: Path | None = None) -> Recipe:
    """Load a recipe by name. Recipes contain code, so names may never be paths."""
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError(f"invalid recipe name: {name!r}")
    env = os.environ.get("CODESHIFT_RECIPES")
    folder = (root or (Path(env) if env else DEFAULT_ROOT)) / name
    if not (folder / "recipe.yaml").is_file():
        raise LookupError(f"no recipe named {name!r} in {folder.parent}")
    spec = RecipeSpec.model_validate(yaml.safe_load((folder / "recipe.yaml").read_text("utf-8")))
    if spec.name != name:
        raise ValueError(f"recipe in {folder} calls itself {spec.name!r}")

    module_name = f"_codeshift_recipe_{name}"
    module_spec = importlib.util.spec_from_file_location(module_name, folder / "codemod.py")
    if module_spec is None or module_spec.loader is None:
        raise LookupError(f"recipe {name!r} has no codemod.py")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module
    module_spec.loader.exec_module(module)
    codemod: Codemod = module.codemod
    return Recipe(spec=spec, codemod=codemod)
