"""Combine the surface statement and the elaborated telescope into one tree.

Neither source is sufficient alone, which the corpus settles empirically:

* The **statement** is what a human wrote, but 58% of declarations use at least
  one variable bound only in a section ``variable`` line, and one whole source
  database (237 of 949 pairs) exports the field empty. Lean's grammar is also
  user-extensible, so the surface parser tops out around 86%.
* The **telescope** is exact and complete -- it converts for 949 of 949 pairs
  with no unresolved de Bruijn indices -- but it is elaborated, so it has already
  discarded the author's notation.

So the telescope supplies the structure and the statement supplies provenance:
each binder is tagged ``fl:statement`` when the author wrote its name down and
``fl:telescope`` when it had to be recovered. Metrics can then treat
author-stated content differently from inherited context, which matters because
the natural-language side only ever states the former explicitly.

Usage:
    from nlfl.fl import decl
    result = decl.from_properties(pair["formal_language_entity"]["properties"])
    result.tree            # complete, provenance-tagged ir.Node
    result.stats["stated_binders"]
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping

from .. import ir
from ..ir import Node
from . import parse as fl_parse
from . import telescope as fl_telescope


@dataclass
class Declaration:
    """One Lean declaration as a single comparable tree."""

    name: str
    kind: str
    tree: Node
    telescope: fl_telescope.Telescope
    surface: fl_parse.StatementParse | None
    surface_error: str | None
    stats: dict[str, int] = field(default_factory=dict)

    @property
    def surface_parsed(self) -> bool:
        return self.surface is not None

    def skeleton(self) -> str:
        return ir.skeleton(self.tree)


def _short_name_index(dependencies: Any) -> dict[str, str]:
    """Map unambiguous short names to fully qualified constant names.

    Only unique short names are kept: an ambiguous one would silently bind a
    surface identifier to the wrong constant, which is worse than leaving it
    unresolved for the grounding stage to handle.
    """
    if not isinstance(dependencies, (list, tuple)):
        return {}
    counts: dict[str, list[str]] = {}
    for entry in dependencies:
        full = entry if isinstance(entry, str) else str(entry.get("name", ""))
        if not full:
            continue
        counts.setdefault(full.rsplit(".", 1)[-1], []).append(full)
    return {short: names[0] for short, names in counts.items() if len(set(names)) == 1}


def _retag(node: Node, stated: frozenset[str]) -> Node:
    """Mark binders the author actually wrote as ``fl:statement``."""
    children = tuple(_retag(child, stated) for child in node.children)
    if node.kind in ir.BINDER_KINDS and node.label:
        src = "fl:statement" if node.label in stated else "fl:telescope"
        return Node(node.kind, node.label, children, src=src,
                    anchor=node.anchor, attrs=node.attrs)
    return Node(node.kind, node.label, children, src=node.src,
                anchor=node.anchor, attrs=node.attrs)


def resolve_names(node: Node, index: Mapping[str, str]) -> Node:
    """Promote surface identifiers to fully qualified constants where certain.

    Applied to a surface tree, whose bare identifiers carry no namespace. Names
    absent from the index stay ``Var`` -- the parser cannot know whether an
    identifier is a local or a global, and guessing would corrupt the variable
    overlap metrics.
    """
    children = tuple(resolve_names(child, index) for child in node.children)
    if node.kind == "Var" and node.label in index:
        return Node("Const", index[node.label], children, src=node.src,
                    anchor=node.anchor, attrs=node.attrs)
    return Node(node.kind, node.label, children, src=node.src,
                anchor=node.anchor, attrs=node.attrs)


def from_properties(properties: Mapping[str, Any]) -> Declaration:
    """Build the comparable tree for one ``:LeanDeclaration`` node's properties."""
    name = str(properties.get("name") or "")
    kind = str(properties.get("kind") or "")

    raw = properties.get("type_syntax")
    if isinstance(raw, str):
        raw = json.loads(raw) if raw.strip() else None
    if raw is None:
        raise ir.IRError(f"{name or '<unnamed>'} has no type_syntax")
    tel = fl_telescope.from_type_syntax(raw)

    surface: fl_parse.StatementParse | None = None
    surface_error: str | None = None
    text = fl_parse.statement_text(dict(properties))
    if text:
        try:
            surface = fl_parse.parse_statement(text)
        except fl_parse.ParseError as error:
            surface_error = str(error)
    else:
        surface_error = "no statement or content text"

    if surface is not None:
        index = _short_name_index(properties.get("dependencies"))
        surface = fl_parse.StatementParse(
            surface.signature, resolve_names(surface.tree, index), surface.stats
        )
        # Every binder the author wrote, at any depth -- not just the top-level
        # groups. A quantifier inside a hypothesis type or inside the goal was
        # still written down, so counting only groups would misreport almost
        # every nested binder as inherited context.
        stated = surface.stated_names() | frozenset(
            node.label for node in surface.tree.walk()
            if node.kind in ir.BINDER_KINDS and node.label
        )
    else:
        stated = frozenset()

    tree = _retag(tel.as_tree(), stated)

    stats = dict(tel.stats)
    stats["surface_parsed"] = int(surface is not None)
    stats["stated_binders"] = sum(
        1 for node in tree.walk()
        if node.kind in ir.BINDER_KINDS and node.src == "fl:statement"
    )
    stats["recovered_binders"] = sum(
        1 for node in tree.walk()
        if node.kind in ir.BINDER_KINDS and node.src == "fl:telescope"
    )
    stats["tree_size"] = tree.size()
    if surface is not None:
        stats["surface_size"] = surface.tree.size()
        stats["surface_unknown_ops"] = surface.stats.get("unknown_ops", 0)
    return Declaration(name, kind, tree, tel, surface, surface_error, stats)
