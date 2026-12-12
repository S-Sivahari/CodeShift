"""Deterministic Pydantic v1 to v2 rewrites.

Rule: rewrite only what is known to behave the same, and report everything else. A call
such as ``x.json()`` is rewritten only when ``x`` is provably a Pydantic model, because the
same method name exists on HTTP responses, dicts and many other objects.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from typing import Any

import libcst as cst
import libcst.matchers as m
from libcst.codemod import CodemodContext
from libcst.codemod.visitors import AddImportsVisitor, RemoveImportsVisitor
from libcst.metadata import (
    Assignment,
    MetadataWrapper,
    ParentNodeProvider,
    PositionProvider,
    QualifiedNameProvider,
    ScopeProvider,
)

from codeshift_agents.recipes import CodemodResult, Issue

BASE_MODELS = frozenset({"pydantic.BaseModel", "pydantic.main.BaseModel"})
DUMP_KWARGS = frozenset(
    {"include", "exclude", "by_alias", "exclude_unset", "exclude_defaults", "exclude_none"}
)
# old name -> (new name, allowed keywords, exact number of positional arguments)
METHODS: dict[str, tuple[str, frozenset[str], int]] = {
    "dict": ("model_dump", DUMP_KWARGS, 0),
    "json": ("model_dump_json", DUMP_KWARGS | {"indent"}, 0),
    "copy": ("model_copy", frozenset({"update", "deep"}), 0),
    "parse_obj": ("model_validate", frozenset(), 1),
    "parse_raw": ("model_validate_json", frozenset(), 1),
    "from_orm": ("model_validate", frozenset(), 1),
    "update_forward_refs": ("model_rebuild", frozenset(), 0),
}
# Methods that return an instance of the model they are called on.
CONSTRUCTORS = frozenset(
    {"parse_obj", "parse_raw", "from_orm", "construct", "copy", "model_copy"}
    | {"model_validate", "model_validate_json", "model_construct"}
)
# Names so common on other types that an unknown receiver is a note, not an open issue.
AMBIGUOUS = frozenset({"json", "copy"})

CONFIG_RENAMES = {
    "allow_population_by_field_name": "populate_by_name",
    "anystr_lower": "str_to_lower",
    "anystr_strip_whitespace": "str_strip_whitespace",
    "anystr_upper": "str_to_upper",
    "keep_untouched": "ignored_types",
    "max_anystr_length": "str_max_length",
    "min_anystr_length": "str_min_length",
    "orm_mode": "from_attributes",
    "schema_extra": "json_schema_extra",
    "validate_all": "validate_default",
}
CONFIG_UNCHANGED = frozenset(
    {"arbitrary_types_allowed", "extra", "frozen", "title", "use_enum_values"}
    | {"validate_assignment"}
)
FIELD_RENAMES = {"min_items": "min_length", "max_items": "max_length"}
JUDGEMENT_SYMBOLS = {
    "pydantic.validator": "validator could not be converted mechanically",
    "pydantic.root_validator": "use model_validator; 'after' mode receives the instance",
    "pydantic.BaseSettings": "moved to the pydantic-settings package",
    "pydantic.parse_obj_as": "use TypeAdapter(T).validate_python",
    "pydantic.parse_raw_as": "use TypeAdapter(T).validate_json",
    "pydantic.parse_file_as": "read the file, then TypeAdapter(T).validate_json",
    "pydantic.schema_of": "use TypeAdapter(T).json_schema",
    "pydantic.validate_arguments": "use validate_call",
    "pydantic.generics.GenericModel": "inherit from BaseModel and Generic[T]",
    "pydantic.Extra": "use string literals for extra",
    "pydantic.error_wrappers.ValidationError": "import ValidationError from pydantic",
}
LEGACY_ATTRS = {
    "__fields__": "use model_fields; values are FieldInfo, not ModelField",
    "__fields_set__": "use model_fields_set",
    "__validators__": "no public equivalent",
}


def _literal_bool(node: cst.BaseExpression) -> bool | None:
    return {"True": True, "False": False}.get(node.value) if isinstance(node, cst.Name) else None


def _literal_str(node: cst.BaseExpression) -> str | None:
    if isinstance(node, cst.SimpleString):
        value = node.evaluated_value
        return value if isinstance(value, str) else None
    return None


class Analysis:
    """Scope-aware facts about one module: which classes and variables are models."""

    def __init__(self, code: str, known_models: frozenset[str]) -> None:
        self.wrapper = MetadataWrapper(cst.parse_module(code))
        self.module = self.wrapper.module
        self._names: Mapping[Any, Any] = self.wrapper.resolve(QualifiedNameProvider)
        self._scopes: Mapping[Any, Any] = self.wrapper.resolve(ScopeProvider)
        self._parents: Mapping[Any, Any] = self.wrapper.resolve(ParentNodeProvider)
        self._positions: Mapping[Any, Any] = self.wrapper.resolve(PositionProvider)

        self.classes: dict[str, cst.ClassDef] = {}
        for found in m.findall(self.module, m.ClassDef()):
            if isinstance(found, cst.ClassDef) and (name := self.name(found)):
                self.classes[name] = found
        self.models = set(BASE_MODELS | known_models)
        grew = True
        while grew:
            fresh = {
                n
                for n, c in self.classes.items()
                if n not in self.models and any(self.name(b.value) in self.models for b in c.bases)
            }
            self.models |= fresh
            grew = bool(fresh)

    def name(self, node: cst.CSTNode) -> str | None:
        """The node's qualified name, or None when it is missing or ambiguous."""
        value = self._names.get(node)
        names = value() if callable(value) else value
        return next(iter(names)).name if names and len(names) == 1 else None

    def line(self, node: cst.CSTNode) -> int:
        return int(self._positions[node].start.line)

    def owner(self, node: cst.CSTNode) -> cst.ClassDef | None:
        """The model class whose body directly contains this statement."""
        parent = self._parents.get(node)
        while isinstance(parent, cst.SimpleStatementLine | cst.IndentedBlock):
            parent = self._parents.get(parent)
        is_model = isinstance(parent, cst.ClassDef) and self.name(parent) in self.models
        return parent if is_model else None

    def overrides(self, model: str, method: str) -> bool:
        """Whether the model or a local ancestor defines this method itself."""
        todo, seen = [model], set()
        while todo:
            current = todo.pop()
            node = self.classes.get(current)
            if node is None or current in seen:
                continue
            seen.add(current)
            if any(
                isinstance(s, cst.FunctionDef) and s.name.value == method for s in node.body.body
            ):
                return True
            todo += [n for b in node.bases if (n := self.name(b.value))]
        return False

    def receiver(self, node: cst.BaseExpression, depth: int = 0) -> str | None:
        """The model that this expression is, or is an instance of; None if not provable."""
        if depth > 8:
            return None
        if (name := self.name(node)) in self.models:
            return name
        if isinstance(node, cst.Await):
            return None
        if isinstance(node, cst.Call):
            if (called := self.name(node.func)) in self.models:
                return called
            if isinstance(node.func, cst.Attribute) and node.func.attr.value in CONSTRUCTORS:
                model = self.receiver(node.func.value, depth + 1)
                return model if model and not self.overrides(model, node.func.attr.value) else None
            return None
        if not isinstance(node, cst.Name) or (scope := self._scopes.get(node)) is None:
            return None
        bindings = list(scope[node.value])
        if len(bindings) != 1 or not isinstance(bindings[0], Assignment):
            return None
        return self._bound_model(bindings[0].node, depth)

    def _bound_model(self, binding: cst.CSTNode, depth: int) -> str | None:
        parent = self._parents.get(binding)
        if isinstance(binding, cst.Param):
            if isinstance(parent, cst.Parameters) and binding in (
                parent.star_arg,
                parent.star_kwarg,
            ):
                return None
            if binding.annotation is not None:
                name = self.name(binding.annotation.annotation)
                return name if name in self.models else None
            function = self._parents.get(parent)
            if isinstance(function, cst.FunctionDef) and isinstance(parent, cst.Parameters):
                first = next(iter((*parent.posonly_params, *parent.params)), None)
                static = any(
                    self.name(d.decorator) == "builtins.staticmethod" for d in function.decorators
                )
                cls = self.owner(function)
                if first is binding and cls is not None and not static:
                    return self.name(cls)
            return None
        if isinstance(parent, cst.AnnAssign) and parent.target is binding:
            name = self.name(parent.annotation.annotation)
            return name if name in self.models else None
        if isinstance(parent, cst.AssignTarget):
            assign = self._parents.get(parent)
            if isinstance(assign, cst.Assign):
                return self.receiver(assign.value, depth + 1)
        return None

    def nullable(self, node: cst.BaseExpression) -> bool:
        if isinstance(node, cst.Name) and node.value == "None":
            return True
        if isinstance(node, cst.BinaryOperation) and isinstance(node.operator, cst.BitOr):
            return self.nullable(node.left) or self.nullable(node.right)
        if isinstance(node, cst.Subscript):
            base = self.name(node.value)
            if base == "typing.Optional":
                return True
            items = [e.slice.value for e in node.slice if isinstance(e.slice, cst.Index)]
            if base == "typing.Union":
                return any(self.nullable(i) for i in items)
            return base == "typing.Annotated" and bool(items) and self.nullable(items[0])
        return self.name(node) in {"typing.Any", "builtins.object"}

    def pre_validator_fields(self, cls: cst.ClassDef) -> list[str]:
        """Every field named by a pre-validator in this class, with repeats."""
        fields: list[str] = []
        for stmt in cls.body.body:
            if not isinstance(stmt, cst.FunctionDef):
                continue
            for deco in stmt.decorators:
                call = deco.decorator
                if isinstance(call, cst.Call) and self.name(call.func) == "pydantic.validator":
                    if any(a.keyword and a.keyword.value == "pre" for a in call.args):
                        fields += [_literal_str(a.value) or "*" for a in call.args if not a.keyword]
        return fields


class Rewriter(cst.CSTTransformer):
    def __init__(self, facts: Analysis) -> None:
        super().__init__()
        self.facts = facts
        self.added: set[str] = set()

    # -- method calls ---------------------------------------------------------------

    def leave_Call(self, original_node: cst.Call, updated_node: cst.Call) -> cst.BaseExpression:
        func, new_func = original_node.func, updated_node.func
        if not isinstance(func, cst.Attribute) or not isinstance(new_func, cst.Attribute):
            return updated_node
        old = func.attr.value
        if old == "construct":
            new = "model_construct"
        elif old in METHODS:
            new, keywords, positional = METHODS[old]
            args = original_node.args
            if (
                any(a.star for a in args)
                or sum(a.keyword is None for a in args) != positional
                or any(a.keyword and a.keyword.value not in keywords for a in args)
            ):
                return updated_node
        else:
            return updated_node
        model = self.facts.receiver(func.value)
        if model is None or self.facts.overrides(model, old):
            return updated_node
        return updated_node.with_changes(func=new_func.with_changes(attr=cst.Name(new)))

    # -- fields ---------------------------------------------------------------------

    def leave_AnnAssign(
        self, original_node: cst.AnnAssign, updated_node: cst.AnnAssign
    ) -> cst.AnnAssign:
        target = original_node.target
        if (
            self.facts.owner(original_node) is None
            or not isinstance(target, cst.Name)
            or target.value.startswith("_")
        ):
            return updated_node
        optional = self.facts.nullable(original_node.annotation.annotation)
        value = original_node.value
        if value is None:
            return updated_node.with_changes(value=cst.Name("None")) if optional else updated_node
        if not isinstance(value, cst.Call) or self.facts.name(value.func) != "pydantic.Field":
            return updated_node
        call = updated_node.value
        if not isinstance(call, cst.Call) or any(a.star for a in call.args):
            return updated_node
        args = [self._field_arg(a) for a in call.args]
        has_default = any(
            a.keyword is None or a.keyword.value in {"default", "default_factory"} for a in args
        )
        if optional and not has_default:
            comma = cst.Comma(whitespace_after=cst.SimpleWhitespace(" "))
            equal = cst.AssignEqual(cst.SimpleWhitespace(""), cst.SimpleWhitespace(""))
            args.insert(
                0,
                cst.Arg(
                    keyword=cst.Name("default"),
                    value=cst.Name("None"),
                    equal=equal,
                    comma=comma if args else cst.MaybeSentinel.DEFAULT,
                ),
            )
        return updated_node.with_changes(value=call.with_changes(args=args))

    @staticmethod
    def _field_arg(arg: cst.Arg) -> cst.Arg:
        key = arg.keyword.value if arg.keyword else None
        if key in FIELD_RENAMES:
            return arg.with_changes(keyword=cst.Name(FIELD_RENAMES[key]))
        if key == "regex":
            # v1 uses re.match, which anchors at the start. Only '^...' means the same in v2,
            # and alternation escapes a leading anchor. Lookaround does not exist in v2.
            text = _literal_str(arg.value)
            if text and text.startswith("^") and "|" not in text and "(?" not in text:
                return arg.with_changes(keyword=cst.Name("pattern"))
        if key == "allow_mutation" and (flag := _literal_bool(arg.value)) is not None:
            return arg.with_changes(keyword=cst.Name("frozen"), value=cst.Name(str(not flag)))
        return arg

    # -- validators -----------------------------------------------------------------

    def leave_FunctionDef(
        self, original_node: cst.FunctionDef, updated_node: cst.FunctionDef
    ) -> cst.FunctionDef:
        cls = self.facts.owner(original_node)
        if cls is None or not original_node.decorators:
            return updated_node
        first, *rest = original_node.decorators
        call = first.decorator
        if not isinstance(call, cst.Call) or self.facts.name(call.func) != "pydantic.validator":
            return updated_node
        has_classmethod = len(rest) == 1 and self.facts.name(rest[0].decorator) == (
            "builtins.classmethod"
        )
        if rest and not has_classmethod:
            return updated_node
        params = original_node.params
        if (
            len(params.posonly_params) + len(params.params) != 2
            or params.kwonly_params
            or isinstance(params.star_arg, cst.Param)
            or params.star_kwarg
        ):
            return updated_node
        if m.findall(
            original_node.body,
            m.Raise(exc=m.Name("TypeError") | m.Call(func=m.Name("TypeError"))),
        ):
            return updated_node

        args: list[cst.Arg] = []
        pre = False
        for arg in call.args:
            if arg.star:
                return updated_node
            key = arg.keyword.value if arg.keyword else None
            if key is None:
                if _literal_str(arg.value) is None:
                    return updated_node
                args.append(arg)
            elif key == "check_fields":
                args.append(arg)
            elif key in {"pre", "always", "each_item"}:
                flag = _literal_bool(arg.value)
                if flag is None or (flag and key != "pre"):
                    return updated_node
                pre = pre or flag
            elif key != "allow_reuse":
                return updated_node
        if pre:
            mine = {_literal_str(a.value) for a in args if a.keyword is None}
            every = self.facts.pre_validator_fields(cls)
            if len(every) > 1 and (
                "*" in every or any(every.count(f) > 1 for f in mine if f is not None)
            ):
                return updated_node
            args.append(
                cst.Arg(
                    keyword=cst.Name("mode"),
                    value=cst.SimpleString('"before"'),
                    equal=cst.AssignEqual(cst.SimpleWhitespace(""), cst.SimpleWhitespace("")),
                )
            )
        args = [
            a.with_changes(
                comma=cst.MaybeSentinel.DEFAULT,
                whitespace_after_arg=cst.SimpleWhitespace(""),
            )
            for a in args
        ]
        self.added.add("field_validator")
        head = updated_node.decorators[0].with_changes(
            decorator=cst.Call(func=cst.Name("field_validator"), args=args)
        )
        tail = updated_node.decorators[1:] or [cst.Decorator(cst.Name("classmethod"))]
        return updated_node.with_changes(decorators=[head, *tail])

    # -- class Config ---------------------------------------------------------------

    def leave_ClassDef(
        self, original_node: cst.ClassDef, updated_node: cst.ClassDef
    ) -> cst.BaseStatement:
        if original_node.name.value != "Config" or self.facts.owner(original_node) is None:
            return updated_node
        if original_node.bases or original_node.keywords or original_node.decorators:
            return updated_node
        args: list[cst.Arg] = []
        for stmt in original_node.body.body:
            small = stmt.body if isinstance(stmt, cst.SimpleStatementLine) else [stmt]
            for item in small:
                if isinstance(item, cst.Pass):
                    continue
                if (
                    not isinstance(item, cst.Assign)
                    or len(item.targets) != 1
                    or not isinstance(item.targets[0].target, cst.Name)
                    or (entry := self._config(item.targets[0].target.value, item.value)) is None
                ):
                    return updated_node
                key, value = entry
                equal = cst.AssignEqual(cst.SimpleWhitespace(""), cst.SimpleWhitespace(""))
                args.append(cst.Arg(keyword=cst.Name(key), value=value, equal=equal))
        self.added.add("ConfigDict")
        comments = [
            cst.EmptyLine(comment=c)
            for c in m.findall(original_node.body, m.Comment())
            if isinstance(c, cst.Comment)
        ]
        return cst.SimpleStatementLine(
            body=[
                cst.Assign(
                    targets=[cst.AssignTarget(cst.Name("model_config"))],
                    value=cst.Call(func=cst.Name("ConfigDict"), args=args),
                )
            ],
            leading_lines=[*original_node.leading_lines, *comments],
        )

    def _config(self, key: str, value: cst.BaseExpression) -> tuple[str, cst.BaseExpression] | None:
        if key == "allow_mutation":
            flag = _literal_bool(value)
            return None if flag is None else ("frozen", cst.Name(str(not flag)))
        if key == "extra":
            name = self.facts.name(value) or ""
            if name.startswith("pydantic.Extra."):
                return "extra", cst.SimpleString(f'"{name.rsplit(".", 1)[1]}"')
            return ("extra", value) if _literal_str(value) else None
        if key in CONFIG_RENAMES:
            return CONFIG_RENAMES[key], value
        return (key, value) if key in CONFIG_UNCHANGED else None


class Scanner(cst.CSTVisitor):
    """Report v1 usage that is still present after the rewrite."""

    def __init__(self, facts: Analysis) -> None:
        super().__init__()
        self.facts = facts
        self.unresolved: list[Issue] = []
        self.notes: list[Issue] = []

    def _open(self, node: cst.CSTNode, symbol: str, reason: str) -> None:
        self.unresolved.append(Issue(self.facts.line(node), symbol, reason))

    def visit_Import(self, node: cst.Import) -> bool:
        return False

    def visit_ImportFrom(self, node: cst.ImportFrom) -> bool:
        return False

    def visit_Name(self, node: cst.Name) -> None:
        self._symbol(node)

    def visit_Attribute(self, node: cst.Attribute) -> None:
        self._symbol(node)
        if reason := LEGACY_ATTRS.get(node.attr.value):
            self._open(node, node.attr.value, reason)

    def _symbol(self, node: cst.CSTNode) -> None:
        name = self.facts.name(node)
        if name and (reason := JUDGEMENT_SYMBOLS.get(name)):
            self._open(node, name, reason)

    def visit_ClassDef(self, node: cst.ClassDef) -> None:
        if node.name.value == "Config" and self.facts.owner(node) is not None:
            self._open(node, "class Config", "has settings with no mechanical equivalent")

    def visit_FunctionDef(self, node: cst.FunctionDef) -> None:
        if node.name.value in {"dict", "json", "copy"} and self.facts.owner(node) is not None:
            self._open(node, f"def {node.name.value}", "overrides a renamed BaseModel method")

    def visit_AnnAssign(self, node: cst.AnnAssign) -> None:
        if self.facts.owner(node) is None:
            return
        annotation = node.annotation.annotation
        if isinstance(annotation, cst.SimpleString) and node.value is None:
            try:
                text = ast.unparse(ast.parse(annotation.evaluated_value, mode="eval"))
            except (SyntaxError, TypeError, ValueError):
                text = "None"
            if "Optional" in text or "None" in text or text in {"Any", "typing.Any"}:
                self._open(node, "quoted optional", "optional fields need an explicit default")
        if m.matches(node, m.AnnAssign(value=m.Name("None"))) and not (
            self.facts.nullable(annotation) or isinstance(annotation, cst.SimpleString)
        ):
            self._open(node, "= None", "v1 made this field optional implicitly; v2 rejects None")

    def visit_Call(self, node: cst.Call) -> None:
        name = self.facts.name(node.func) or ""
        if name == "pydantic.Field" or name.startswith("pydantic.con"):
            for arg in node.args:
                key = arg.keyword.value if arg.keyword else ""
                if key in {"regex", "const", "unique_items", "allow_mutation", *FIELD_RENAMES}:
                    self._open(node, f"{key}=", "argument removed or changed meaning in v2")
        if not isinstance(node.func, cst.Attribute):
            return
        method = node.func.attr.value
        model = self.facts.receiver(node.func.value)
        if method == "model_dump_json" and model:
            self.notes.append(
                Issue(self.facts.line(node), method, "JSON whitespace differs from v1 .json()")
            )
        if model is not None:
            legacy = method in METHODS or method in {"construct", "schema", "schema_json"}
            if legacy or method == "validate":
                self._open(node, f".{method}()", "v1 model method that needs judgement")
        elif method in AMBIGUOUS:
            self.notes.append(
                Issue(self.facts.line(node), f".{method}()", "receiver type is unknown")
            )
        elif method in METHODS:
            self._open(node, f".{method}()", "looks like a v1 model method; receiver is unknown")


def codemod(code: str, known_models: frozenset[str] = frozenset()) -> CodemodResult:
    """Migrate one file. ``known_models`` names models defined in other modules, as imported."""
    facts = Analysis(code, known_models)
    rewriter = Rewriter(facts)
    tree = facts.module.visit(rewriter)
    if tree.code != facts.module.code:
        context = CodemodContext()
        for name in sorted(rewriter.added):
            AddImportsVisitor.add_needed_import(context, "pydantic", name)
        for name in ("validator", "Extra"):
            RemoveImportsVisitor.remove_unused_import(context, "pydantic", name)
        tree = AddImportsVisitor(context).transform_module(tree)
        tree = RemoveImportsVisitor(context).transform_module(tree)
    after = Analysis(tree.code, known_models)
    scanner = Scanner(after)
    after.module.visit(scanner)
    return CodemodResult(
        code=tree.code,
        changed=tree.code != code,
        unresolved=sorted(set(scanner.unresolved), key=lambda i: (i.line, i.symbol)),
        notes=sorted(set(scanner.notes), key=lambda i: (i.line, i.symbol)),
    )
