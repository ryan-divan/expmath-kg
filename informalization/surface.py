"""Parser and lightweight IR adapter for lean-kg ``type_syntax`` records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .model import RenderResult
from .render import Renderer
from .schema import Expr, Level, SchemaError


@dataclass(frozen=True)
class SurfaceExpr:
    tag: str
    path: str
    data: Mapping[str, Any]

    def child(self, name: str) -> "SurfaceExpr":
        value = self.data.get(name)
        if not isinstance(value, SurfaceExpr):
            raise SchemaError(f"{self.path}.{name} is not a surface expression")
        return value


_TAGS = {
    "ident", "global", "sort", "lit_nat", "lit_str", "app", "op",
    "binder", "let", "proj", "mvar", "bvar", "truncated",
}
_BINDER_INFO = {"default", "implicit", "strictImplicit", "instImplicit"}


def _required(obj: Mapping[str, Any], key: str, path: str) -> Any:
    if key not in obj:
        raise SchemaError(f"missing {path}.{key}")
    return obj[key]


def parse_surface(obj: Any, path: str = "$") -> SurfaceExpr:
    """Validate a serialized ``SurfaceExprRecord`` recursively."""
    if not isinstance(obj, Mapping):
        raise SchemaError(f"{path} must be an object")
    tag = obj.get("type")
    if tag not in _TAGS:
        raise SchemaError(f"unknown surface-expression tag {tag!r} at {path}")
    data: dict[str, Any] = dict(obj)
    data.pop("type", None)

    if tag in {"ident", "global", "sort"}:
        if not isinstance(_required(obj, "name", path), str):
            raise SchemaError(f"{path}.name must be a string")
    elif tag in {"lit_nat", "lit_str"}:
        _required(obj, "value", path)
    elif tag in {"app", "op"}:
        if tag == "app":
            data["fn"] = parse_surface(_required(obj, "fn", path), f"{path}.fn")
        elif not isinstance(_required(obj, "op", path), str):
            raise SchemaError(f"{path}.op must be a string")
        args = _required(obj, "args", path)
        if not isinstance(args, list):
            raise SchemaError(f"{path}.args must be an array")
        data["args"] = tuple(parse_surface(arg, f"{path}.args[{i}]") for i, arg in enumerate(args))
    elif tag == "binder":
        if obj.get("kind") not in {"forall", "lambda"}:
            raise SchemaError(f"invalid binder kind at {path}")
        if obj.get("binder_info") not in _BINDER_INFO:
            raise SchemaError(f"invalid binder_info at {path}")
        data["domain"] = parse_surface(_required(obj, "domain", path), f"{path}.domain")
        data["body"] = parse_surface(_required(obj, "body", path), f"{path}.body")
    elif tag == "let":
        data["decl_type"] = parse_surface(_required(obj, "decl_type", path), f"{path}.decl_type")
        data["value"] = parse_surface(_required(obj, "value", path), f"{path}.value")
        data["body"] = parse_surface(_required(obj, "body", path), f"{path}.body")
    elif tag == "proj":
        data["expr"] = parse_surface(_required(obj, "expr", path), f"{path}.expr")
    elif tag == "bvar" and not isinstance(_required(obj, "idx", path), int):
        raise SchemaError(f"{path}.idx must be an integer")
    return SurfaceExpr(str(tag), path, data)


_OP_CONSTANTS = {
    "=": "Eq", "≍": "HEq", "↔": "Iff", "∧": "And", "∨": "Or", "¬": "Not",
    "<": "LT.lt", "≤": "LE.le", ">": "GT.gt", "≥": "GE.ge",
    "+": "HAdd.hAdd", "-": "HSub.hSub", "*": "HMul.hMul", "/": "HDiv.hDiv", "^": "HPow.hPow",
}


def _sort_level(name: str, path: str) -> Level:
    if name == "Prop":
        return Level("zero", path, {})
    # The surface exporter uses Type for Sort 1 and strings such as
    # ``Sort u+1`` for higher type universes. Other Sorts remain genuinely
    # universe-polymorphic and are labeled as sorts by the renderer.
    compact = name.replace(" ", "")
    if name == "Type" or compact.endswith("+1") or "succ" in compact.lower():
        return Level("succ", path, {"level": Level("zero", path + ".base", {})})
    return Level("param", path, {"name": name})


def lower_surface(node: SurfaceExpr) -> Expr:
    """Lower the flat surface tree into the renderer's small structural IR."""
    tag, data, path = node.tag, node.data, node.path
    if tag == "ident":
        return Expr("fvar", path, {"id": data["name"]})
    if tag == "global":
        return Expr("const", path, {"name": data["name"], "levels": ()})
    if tag == "sort":
        return Expr("sort", path, {"level": _sort_level(str(data["name"]), path + ".name")})
    if tag in {"lit_nat", "lit_str", "bvar", "truncated"}:
        return Expr(tag, path, data)
    if tag == "mvar":
        return Expr("mvar", path, {"id": data.get("name", "?")})
    if tag == "app":
        result = lower_surface(node.child("fn"))
        for arg in data["args"]:
            result = Expr("app", path, {"fn": result, "arg": lower_surface(arg)})
        return result
    if tag == "op":
        args = [lower_surface(arg) for arg in data["args"]]
        op = str(data["op"])
        if op == "→" and len(args) == 2:
            return Expr("forall", path, {"binder_name": "_", "binder_info": "default", "domain": args[0], "body": args[1]})
        head = Expr("const", path + ".op", {"name": _OP_CONSTANTS.get(op, op), "levels": ()})
        result = head
        for arg in args:
            result = Expr("app", path, {"fn": result, "arg": arg})
        return result
    if tag == "binder":
        lowered_tag = "forall" if data["kind"] == "forall" else "lam"
        return Expr(lowered_tag, path, {
            "binder_name": data.get("name", "_"), "binder_info": data["binder_info"],
            "domain": lower_surface(node.child("domain")), "body": lower_surface(node.child("body")),
        })
    if tag == "let":
        return Expr("let", path, {
            "name": data.get("name", "_"), "decl_type": lower_surface(node.child("decl_type")),
            "value": lower_surface(node.child("value")), "body": lower_surface(node.child("body")),
        })
    if tag == "proj":
        return Expr("proj", path, {"type_name": data.get("type_name", ""), "idx": data.get("idx", 0), "expr": lower_surface(node.child("expr"))})
    raise AssertionError(f"unsupported parsed surface tag {tag}")


def render_syntax(record: SurfaceExpr | dict[str, Any], *, declaration_kind: str | None = None) -> RenderResult:
    surface = record if isinstance(record, SurfaceExpr) else parse_surface(record)
    return Renderer(declaration_kind).render(lower_surface(surface))
