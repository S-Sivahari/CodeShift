"""The important tests here execute code under real Pydantic v1 and v2 and compare results."""

from __future__ import annotations

import json
import re
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from codeshift_agents.recipes import CodemodResult, load_recipe

migrate = load_recipe("pydantic_v1_to_v2").codemod


def run(source: str, known: frozenset[str] = frozenset()) -> CodemodResult:
    return migrate(source, known)


def symbols(result: CodemodResult) -> list[str]:
    return [i.symbol for i in result.unresolved]


def load(source: str, name: str) -> dict[str, Any]:
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(source, name, "exec"), module.__dict__)  # noqa: S102 - fixed test sources
    return module.__dict__


def outcome(fn: Callable[[], Any]) -> tuple[str, Any]:
    try:
        return "ok", fn()
    except ValueError:  # both versions' ValidationError
        return "invalid", None


SOURCE = """
from typing import Any, List, Optional, Union
from pydantic import BaseModel, Extra, Field, validator

class Base(BaseModel):
    class Config:
        # reject typos
        extra = Extra.forbid
        anystr_strip_whitespace = True

class User(Base):
    name: str
    nick: Optional[str]
    extra_data: Any
    either: Union[int, None]
    tags: List[str] = Field(default_factory=list, max_items=2)
    code: Optional[str] = Field(description="x", regex="^[a-z]+$")
    age: int = 0

    @validator("name", "nick", allow_reuse=True)
    def not_bob(cls, v):
        if v == "bob":
            raise ValueError("no bob")
        return v and v.title()

    @validator("age", pre=True)
    def parse_age(cls, v):
        return v or 0

    def as_dict(self):
        return self.dict(exclude_none=True)

def roundtrip(data: dict):
    user = User.parse_obj(data)
    again = User.parse_raw(user.json())
    return [user.dict(), again.as_dict(), user.copy(update={"age": 9}).dict()]
"""


@pytest.fixture(scope="module")
def versions() -> tuple[dict[str, Any], dict[str, Any]]:
    """The same module under real v1 and, after migration, under real v2."""
    result = run(SOURCE)
    assert result.unresolved == []
    old = load(SOURCE.replace("from pydantic import", "from pydantic.v1 import"), "cs_old")
    return old, load(result.code, "cs_new")


@pytest.mark.parametrize(
    "data",
    [
        {"name": "ann"},
        {"name": " ann ", "nick": None, "age": None},
        {"name": "ann", "nick": "bob"},
        {"name": "bob"},
        {"name": "ann", "tags": ["a", "b", "c"]},
        {"name": "ann", "code": "abc"},
        {"name": "ann", "code": "ABC"},
        {"name": "ann", "typo": 1},
        {"name": "ann", "either": 3, "extra_data": [1]},
        {"nick": "x"},
    ],
)
def test_migrated_code_behaves_like_v1(
    versions: tuple[dict[str, Any], dict[str, Any]], data: dict[str, Any]
) -> None:
    old, new = versions
    assert outcome(lambda: old["roundtrip"](data)) == outcome(lambda: new["roundtrip"](data))


def test_output_shape_and_idempotence() -> None:
    code = run(SOURCE).code
    imported = re.search(r"^from pydantic import (.+)$", code, re.MULTILINE)
    assert imported is not None
    assert set(imported[1].split(", ")) == {"BaseModel", "ConfigDict", "Field", "field_validator"}
    assert 'model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)' in code
    assert "# reject typos" in code
    assert '@field_validator("age", mode="before")\n    @classmethod' in code
    assert 'Field(default=None, description="x", pattern="^[a-z]+$")' in code
    assert not run(code).changed


def test_lookalike_methods_on_other_types_are_untouched() -> None:
    src = (
        "import requests\n"
        "def f(d: dict):\n"
        "    r = requests.get('u')\n"
        "    return r.json(), d.copy()\n"
    )
    result = run(src)
    assert not result.changed and result.unresolved == []
    assert [n.symbol for n in result.notes] == [".copy()", ".json()"]


def test_unknown_receiver_is_reported_not_rewritten() -> None:
    result = run("def f(x):\n    return x.dict()\n")
    assert not result.changed
    assert [(i.line, i.symbol) for i in result.unresolved] == [(2, ".dict()")]


def test_rebound_variable_is_not_assumed_to_be_a_model() -> None:
    src = (
        "from pydantic import BaseModel\n"
        "class A(BaseModel):\n    x: int\n"
        "def f(g):\n    a = A(x=1)\n    a = g(a)\n    return a.dict()\n"
    )
    assert "a.dict()" in run(src).code


def test_models_from_other_modules() -> None:
    src = "from app.models import User\ndef f(u: User):\n    return u.dict()\n"
    assert symbols(run(src)) == [".dict()"]
    result = run(src, frozenset({"app.models.User"}))
    assert "u.model_dump()" in result.code and result.unresolved == []


def test_overridden_method_is_left_for_judgement() -> None:
    src = (
        "from pydantic import BaseModel\n"
        "class A(BaseModel):\n"
        "    x: int\n"
        "    def dict(self, **kw):\n        return {'x': 0}\n"
        "class B(A):\n    pass\n"
        "B(x=1).dict()\n"
    )
    result = run(src)
    assert not result.changed
    assert symbols(result) == ["def dict", ".dict()"]


MODEL = (
    "from typing import List\nfrom pydantic import BaseModel, Field, validator, root_validator\n"
)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (
            "    x: int\n    @validator('x')\n    def c(cls, v, values):\n        return v\n",
            "pydantic.validator",
        ),
        (
            "    x: int\n    @validator('x', always=True)\n    def c(cls, v):\n        return v\n",
            "pydantic.validator",
        ),
        (
            "    x: List[int]\n    @validator('x', each_item=True)\n"
            "    def c(cls, v):\n        return v\n",
            "pydantic.validator",
        ),
        (
            "    x: int\n    @validator('x')\n    def c(cls, v):\n        raise TypeError('no')\n",
            "pydantic.validator",
        ),
        (
            "    x: int\n    @root_validator\n    def c(cls, values):\n        return values\n",
            "pydantic.root_validator",
        ),
        ("    x: int = None\n", "= None"),
        ("    x: str = Field('', regex='b')\n", "regex="),
        ("    x: str = Field('', regex='^a|b')\n", "regex="),
        ("    x: 'Optional[int]'\n", "quoted optional"),
        ("    x: int\n    class Config:\n        fields = {'x': 'y'}\n", "class Config"),
    ],
)
def test_unsafe_changes_are_reported_and_left_alone(body: str, expected: str) -> None:
    result = run(f"{MODEL}class A(BaseModel):\n{body}")
    assert symbols(result) == [expected]
    assert body in result.code


def test_repeated_pre_validators_keep_v1_order_by_not_migrating() -> None:
    pre = "    @validator('x', pre=True)\n    def {0}(cls, v):\n        return v\n"
    src = f"{MODEL}class A(BaseModel):\n    x: int\n{pre.format('a')}{pre.format('b')}"
    assert symbols(run(src)) == ["pydantic.validator"] * 2


def test_json_whitespace_change_is_noted() -> None:
    src = "from pydantic import BaseModel\nclass A(BaseModel):\n    x: int\ns = A(x=1).json()\n"
    result = run(src)
    assert [n.symbol for n in result.notes] == ["model_dump_json"]
    old = load(src.replace("from pydantic", "from pydantic.v1"), "cs_old_json")["s"]
    new = load(result.code, "cs_new_json")["s"]
    assert old != new and json.loads(old) == json.loads(new)


@pytest.mark.parametrize("name", ["../evil", "/abs", "A", "", "a/b"])
def test_recipe_names_cannot_be_paths(name: str) -> None:
    with pytest.raises(ValueError, match="invalid recipe name"):
        load_recipe(name)


def test_missing_recipe(tmp_path: Path) -> None:
    with pytest.raises(LookupError):
        load_recipe("nope", tmp_path)
