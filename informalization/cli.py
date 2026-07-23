"""Command-line interface for records, declarations, and lean-kg outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from .render import render_expr
from .surface import render_syntax


def _declarations(value: Any) -> Iterable[dict[str, Any]]:
    if isinstance(value, dict) and "commands" in value:
        for command in value.get("commands", []):
            yield from command.get("declarations", [])
    elif isinstance(value, dict) and ("type_syntax" in value or "type_expr" in value):
        yield value
    elif isinstance(value, dict) and isinstance(value.get("type"), str):
        tag = value["type"]
        surface_only = {"ident", "global", "op", "binder"}
        looks_surface = (
            tag in surface_only
            or (tag == "sort" and "name" in value)
            or (tag == "app" and isinstance(value.get("args"), list))
        )
        key = "type_syntax" if looks_surface else "type_expr"
        yield {"name": None, "kind": None, key: value}
    elif isinstance(value, list):
        for item in value:
            yield from _declarations(item)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON expression, declaration, or lean-kg output")
    parser.add_argument("--json", action="store_true", help="emit tokens and anchors as JSONL")
    args = parser.parse_args(argv)
    value = json.loads(args.input.read_text())
    for declaration in _declarations(value):
        if "type_syntax" in declaration:
            result = render_syntax(declaration["type_syntax"], declaration_kind=declaration.get("kind"))
        else:
            result = render_expr(declaration["type_expr"], declaration_kind=declaration.get("kind"))
        if args.json:
            print(json.dumps({"name": declaration.get("name"), **result.to_dict()}, ensure_ascii=False))
        else:
            prefix = f"{declaration.get('name')}: " if declaration.get("name") else ""
            print(prefix + result.text)
    return 0
