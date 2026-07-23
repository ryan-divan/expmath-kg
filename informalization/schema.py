"""Strict, dependency-free parser for lean-kg kernel expression records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


class SchemaError(ValueError):
    pass


@dataclass(frozen=True)
class Expr:
    tag: str
    path: str
    data: Mapping[str, Any]

    def child(self, name: str) -> "Expr":
        value = self.data.get(name)
        if not isinstance(value, Expr):
            raise SchemaError(f"{self.path}.{name} is not an expression")
        return value


@dataclass(frozen=True)
class Level:
    tag: str
    path: str
    data: Mapping[str, Any]


_LEAVES = {"bvar", "fvar", "mvar", "sort", "const", "lit_nat", "lit_str", "truncated"}
_BINDERS = {"lam", "forall"}
_BINDER_INFO = {"default", "implicit", "strictImplicit", "instImplicit"}
_LEVEL_TAGS = {"zero", "succ", "max", "imax", "param", "mvar", "truncated"}


def _required(obj: Mapping[str, Any], key: str, path: str) -> Any:
    if key not in obj:
        raise SchemaError(f"missing {path}.{key}")
    return obj[key]


def parse_level(obj: Any, path: str) -> Level:
    if not isinstance(obj, Mapping) or obj.get("type") not in _LEVEL_TAGS:
        raise SchemaError(f"invalid universe level at {path}")
    tag = str(obj["type"])
    data: dict[str, Any] = dict(obj)
    data.pop("type", None)
    if tag == "succ":
        data["level"] = parse_level(_required(obj, "level", path), f"{path}.level")
    elif tag in {"max", "imax"}:
        data["left"] = parse_level(_required(obj, "left", path), f"{path}.left")
        data["right"] = parse_level(_required(obj, "right", path), f"{path}.right")
    elif tag in {"param", "mvar"} and not isinstance(_required(obj, "name", path), str):
        raise SchemaError(f"{path}.name must be a string")
    return Level(tag, path, data)


def parse_expr(obj: Any, path: str = "$") -> Expr:
    """Parse and validate one ``ExprRecord`` JSON object.

    Children are represented as :class:`Expr` objects and every node keeps a
    stable JSONPath-like anchor. Unknown tags fail loudly instead of silently
    disappearing from a training token stream.
    """
    if not isinstance(obj, Mapping):
        raise SchemaError(f"{path} must be an object")
    tag = obj.get("type")
    if not isinstance(tag, str):
        if isinstance(tag, Mapping):
            raise SchemaError(
                f"{path} looks like a pre-fix let record whose duplicate 'type' key "
                "overwrote its discriminator; re-extract it with the fixed exporter"
            )
        raise SchemaError(f"{path}.type must be a string discriminator")
    if tag not in _LEAVES | _BINDERS | {"app", "let", "mdata", "proj"}:
        raise SchemaError(f"unknown expression tag {tag!r} at {path}")

    data: dict[str, Any] = dict(obj)
    data.pop("type", None)
    if tag in _BINDERS:
        info = _required(obj, "binder_info", path)
        if info not in _BINDER_INFO:
            raise SchemaError(f"invalid binder_info {info!r} at {path}")
        data["domain"] = parse_expr(_required(obj, "domain", path), f"{path}.domain")
        data["body"] = parse_expr(_required(obj, "body", path), f"{path}.body")
    elif tag == "app":
        data["fn"] = parse_expr(_required(obj, "fn", path), f"{path}.fn")
        data["arg"] = parse_expr(_required(obj, "arg", path), f"{path}.arg")
    elif tag == "let":
        if "decl_type" not in obj:
            raise SchemaError(f"missing {path}.decl_type (old duplicate-key let JSON cannot be recovered)")
        data["decl_type"] = parse_expr(obj["decl_type"], f"{path}.decl_type")
        data["value"] = parse_expr(_required(obj, "value", path), f"{path}.value")
        data["body"] = parse_expr(_required(obj, "body", path), f"{path}.body")
    elif tag == "mdata":
        data["expr"] = parse_expr(_required(obj, "expr", path), f"{path}.expr")
    elif tag == "proj":
        data["expr"] = parse_expr(_required(obj, "expr", path), f"{path}.expr")
    elif tag == "bvar" and not isinstance(_required(obj, "idx", path), int):
        raise SchemaError(f"{path}.idx must be an integer")
    elif tag in {"fvar", "mvar", "const"}:
        key = "name" if tag == "const" else "id"
        if not isinstance(_required(obj, key, path), str):
            raise SchemaError(f"{path}.{key} must be a string")
        if tag == "const":
            levels = _required(obj, "levels", path)
            if not isinstance(levels, list):
                raise SchemaError(f"{path}.levels must be an array")
            data["levels"] = tuple(parse_level(level, f"{path}.levels[{i}]") for i, level in enumerate(levels))
    elif tag in {"lit_nat", "lit_str"}:
        _required(obj, "value", path)
    elif tag == "sort":
        data["level"] = parse_level(_required(obj, "level", path), f"{path}.level")
    return Expr(tag, path, data)
