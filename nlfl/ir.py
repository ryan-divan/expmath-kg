"""The shared intermediate representation both languages target.

A Lean statement and a LaTeX statement are only comparable if they reduce to the
same node vocabulary, so ``Node.kind`` is a closed set and ``Node.label`` holds a
canonical symbol from :mod:`nlfl.vocab`. Anything the parsers cannot canonicalize
becomes ``Unknown`` carrying its surface text -- visible and countable, never
silently dropped.

Three views are derived from a tree, each feeding a different metric family:

``skeleton``
    The ordered sequence of quantifier/connective symbols. Order is semantic
    (``∀∃`` is not ``∃∀``), so this is compared with an edit distance.

``symbols`` / ``variables``
    Multisets, compared with Jaccard and directed containment.

``dependency_graph``
    A ``networkx.DiGraph`` over *entities* -- bound variables, constants,
    propositions, typeclass constraints -- with typed edges. This is a DAG with
    re-entrancy: a variable used in three places is one node with three
    ``occurs_in`` edges. A syntactic parse tree cannot express that, which is
    exactly why the projection exists.

Usage:
    from nlfl import ir
    tree = ir.Node("Forall", "x", (body,))
    ir.skeleton(tree)          # "∀"
    ir.dependency_graph(tree)  # networkx.DiGraph
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Iterator

import networkx as nx

from . import vocab


class IRError(ValueError):
    """Raised when a tree violates the closed node vocabulary."""


# ---------------------------------------------------------------------------
# Node kinds
#
# Grouped by role. ``BINDER_KINDS`` and ``CONNECTIVE_KINDS`` are what the
# skeleton is built from; ``ENTITY_KINDS`` are what become dependency-graph
# vertices.
# ---------------------------------------------------------------------------

BINDER_KINDS = frozenset({"Forall", "Exists", "ExistsUnique", "Lambda", "Let"})
CONNECTIVE_KINDS = frozenset({"And", "Or", "Not", "Implies", "Iff"})
TERM_KINDS = frozenset({"App", "Var", "Const", "Lit", "Op", "Rel"})
TYPING_KINDS = frozenset({"Ascribe", "TypeClass"})
OTHER_KINDS = frozenset({"Unknown", "Hole", "Truncated", "Group"})

KINDS = BINDER_KINDS | CONNECTIVE_KINDS | TERM_KINDS | TYPING_KINDS | OTHER_KINDS

# Where a node came from. Kept on every node so metrics can distinguish, for
# example, a binder written in the Lean source from one recovered out of the
# elaborated telescope.
SOURCES = frozenset({
    "fl:statement", "fl:telescope", "nl:text", "nl:math", "derived", "",
})


@dataclass(frozen=True)
class Node:
    """One IR node.

    ``attrs`` is a tuple of pairs rather than a dict so ``Node`` stays hashable;
    hashability is what lets the structural metrics memoize subtrees and put
    nodes in sets.
    """

    kind: str
    label: str = ""
    children: tuple["Node", ...] = ()
    src: str = ""
    anchor: str = ""
    attrs: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise IRError(f"unknown node kind {self.kind!r}")
        if self.src not in SOURCES:
            raise IRError(f"unknown node source {self.src!r}")

    # -- accessors ---------------------------------------------------------

    def attr(self, key: str, default: str | None = None) -> str | None:
        for name, value in self.attrs:
            if name == key:
                return value
        return default

    def with_attr(self, key: str, value: str) -> "Node":
        kept = tuple((k, v) for k, v in self.attrs if k != key)
        return replace(self, attrs=kept + ((key, value),))

    @property
    def binder_name(self) -> str:
        """For binder kinds, the name of the variable introduced."""
        return self.label

    # -- traversal ---------------------------------------------------------

    def walk(self) -> Iterator["Node"]:
        """Preorder traversal, self first."""
        yield self
        for child in self.children:
            yield from child.walk()

    def size(self) -> int:
        return 1 + sum(child.size() for child in self.children)

    def height(self) -> int:
        return 1 + max((child.height() for child in self.children), default=0)

    # -- display -----------------------------------------------------------

    def pretty(self, indent: int = 0) -> str:
        """Indented text form, used by golden tests and the report CLIs."""
        head = self.kind if not self.label else f"{self.kind}[{self.label}]"
        tag = f" <{self.src}>" if self.src else ""
        lines = ["  " * indent + head + tag]
        for child in self.children:
            lines.append(child.pretty(indent + 1))
        return "\n".join(lines)

    def __str__(self) -> str:
        if not self.children:
            return f"{self.kind}[{self.label}]" if self.label else self.kind
        inner = ", ".join(str(child) for child in self.children)
        head = f"{self.kind}[{self.label}]" if self.label else self.kind
        return f"{head}({inner})"


# ---------------------------------------------------------------------------
# Derived view: skeleton
# ---------------------------------------------------------------------------


def skeleton(node: Node) -> str:
    """Ordered glyph string of every quantifier and connective, in preorder.

    Preorder rather than prenex-only, because the discriminating structure often
    sits below a leading connective (``(∀x, P) → ∃y, Q``). Compared with an edit
    distance, so position and order both matter.
    """
    glyphs: list[str] = []
    for current in node.walk():
        if current.kind in BINDER_KINDS or current.kind in CONNECTIVE_KINDS:
            glyphs.append(vocab.SKELETON_GLYPHS.get(current.kind, "?"))
    return "".join(glyphs)


def prenex(node: Node) -> str:
    """Glyphs of the maximal leading binder chain only.

    This is the classic quantifier-alternation signature. A mismatch here is a
    strong signal, since swapping ``∀∃`` for ``∃∀`` changes the theorem.
    """
    glyphs: list[str] = []
    current = node
    while current.kind in BINDER_KINDS and current.children:
        glyphs.append(vocab.SKELETON_GLYPHS.get(current.kind, "?"))
        current = current.children[-1]
    return "".join(glyphs)


def quantifier_profile(node: Node) -> Counter[str]:
    """Counts of each quantifier and connective kind, order discarded."""
    return Counter(
        current.kind for current in node.walk()
        if current.kind in BINDER_KINDS or current.kind in CONNECTIVE_KINDS
    )


# ---------------------------------------------------------------------------
# Derived view: multisets
# ---------------------------------------------------------------------------


def symbols(node: Node, *, coarse: bool = False) -> Counter[str]:
    """Multiset of canonical symbols mentioned anywhere in the tree.

    With ``coarse=True`` symbols collapse to their vocab family, so ``Arrow``
    and ``Implies`` compare equal -- useful because the NL side writes "if ...
    then" where Lean writes ``→``.
    """
    counts: Counter[str] = Counter()
    for current in node.walk():
        if current.kind in {"Rel", "Op", "Const"} and current.label:
            counts[vocab.family(current.label) if coarse else current.label] += 1
        elif current.kind in BINDER_KINDS or current.kind in CONNECTIVE_KINDS:
            counts[vocab.family(current.kind) if coarse else current.kind] += 1
    return counts


def variables(node: Node) -> Counter[str]:
    """Multiset of variable names, from both binders and occurrences."""
    counts: Counter[str] = Counter()
    for current in node.walk():
        if current.kind == "Var" and current.label:
            counts[current.label] += 1
        elif current.kind in BINDER_KINDS and current.label:
            counts[current.label] += 1
    return counts


def unknowns(node: Node) -> tuple[Node, ...]:
    """Every ``Unknown`` node -- the grounding stage's work list."""
    return tuple(c for c in node.walk() if c.kind == "Unknown")


def coverage(node: Node) -> dict[str, int]:
    """Node counts by resolution status, for the coverage reports."""
    total = 0
    unknown = 0
    truncated = 0
    for current in node.walk():
        total += 1
        if current.kind == "Unknown":
            unknown += 1
        elif current.kind == "Truncated":
            truncated += 1
    return {"nodes": total, "unknown": unknown, "truncated": truncated}


# ---------------------------------------------------------------------------
# Derived view: dependency graph
# ---------------------------------------------------------------------------

# Orientation invariant: entity vertices (variables, constants) are always the
# *source* of their relation edges, never the target. Mixing the two directions
# closes a cycle whenever a typeclass constraint sits deeper in the tree than a
# binder that mentions the same variable, which does occur in this corpus.
EDGE_TYPES = frozenset({
    "binds",       # binder -> the variable entity it introduces
    "domain",      # binder -> its domain/type expression
    "body",        # binder -> the expression it scopes over
    "arg",         # proposition or term -> one of its operands
    "constrained_by",  # variable -> a typeclass constraint on it
    "occurs_in",   # variable or constant entity -> a site where it is used
})


@dataclass
class _GraphBuilder:
    """Accumulates the entity graph while walking the tree.

    ``scopes`` is a stack of ``{variable name: vertex id}`` frames, so a ``Var``
    occurrence resolves to the vertex created by its innermost binder. That
    sharing is what produces re-entrancy.
    """

    graph: nx.DiGraph = field(default_factory=nx.DiGraph)
    counter: int = 0
    scopes: list[dict[str, str]] = field(default_factory=list)

    def fresh(self, prefix: str) -> str:
        self.counter += 1
        return f"{prefix}{self.counter}"

    def add(self, vid: str, **attrs: object) -> str:
        self.graph.add_node(vid, **attrs)
        return vid

    def lookup(self, name: str) -> str | None:
        for frame in reversed(self.scopes):
            if name in frame:
                return frame[name]
        return None

    def occur(self, entity: str, site: str) -> None:
        """Record that ``entity`` is used at ``site``.

        ``networkx.DiGraph`` collapses parallel edges and Weisfeiler-Lehman
        hashing is not implemented for multigraphs, so multiplicity is kept as an
        edge ``count`` and an entity ``uses`` tally instead of as parallel edges.
        Without this, ``x + x`` would be indistinguishable from ``x + y``.
        """
        if self.graph.has_edge(entity, site):
            self.graph.edges[entity, site]["count"] += 1
        else:
            self.graph.add_edge(entity, site, etype="occurs_in", count=1)
        node = self.graph.nodes[entity]
        node["uses"] = node.get("uses", 0) + 1


def dependency_graph(node: Node, *, label_mode: str = "structural") -> nx.DiGraph:
    """Project the tree onto a dependency graph over mathematical entities.

    Vertices carry ``ntype`` (``binder``/``var``/``const``/``prop``/``class``/
    ``unknown``) plus a ``wl`` attribute used as the Weisfeiler-Lehman label.

    ``label_mode`` controls what goes into ``wl``:
    ``"structural"`` uses node type and canonical symbol only; ``"named"`` also
    folds in variable names. Both are computed by the metrics, because name
    agreement between NL and FL turns out to be informative but we do not want
    it entangled with structural agreement.
    """
    if label_mode not in {"structural", "named"}:
        raise IRError(f"unknown label_mode {label_mode!r}")
    builder = _GraphBuilder()
    builder.scopes.append({})
    _project(node, builder, parent=None, role="", label_mode=label_mode)
    return builder.graph


def _wl_label(ntype: str, symbol: str, name: str, label_mode: str) -> str:
    if label_mode == "named" and name:
        return _ascii(f"{ntype}:{symbol}:{name}")
    return _ascii(f"{ntype}:{symbol}")


def _ascii(label: str) -> str:
    """ASCII-safe form of a label.

    ``networkx``'s Weisfeiler-Lehman hashing encodes labels as ASCII, and this
    corpus is full of Greek and blackboard-bold identifiers. Non-ASCII runs are
    replaced by a stable hash of themselves, so distinct names stay distinct --
    which matters, because name sensitivity is the entire purpose of ``named``
    mode.
    """
    if label.isascii():
        return label
    import hashlib

    pieces: list[str] = []
    for char in label:
        if char.isascii():
            pieces.append(char)
        else:
            pieces.append("u" + hashlib.blake2b(
                char.encode("utf-8"), digest_size=3).hexdigest())
    return "".join(pieces)


def _entity(builder: _GraphBuilder, name: str, src: str, label_mode: str) -> str:
    """Vertex for a variable, creating a free-variable vertex if unbound.

    Free variables are given a stable ``free:`` id so that the same unbound name
    used twice resolves to one shared vertex, and so their number is countable --
    58% of Lean statements in this corpus reference variables bound only in a
    section ``variable`` line, and we want that visible, not papered over.
    """
    existing = builder.lookup(name)
    if existing is not None:
        return existing
    vid = f"free:{name}"
    if vid not in builder.graph:
        builder.add(vid, ntype="var", name=name, free=True, src=src,
                    wl=_wl_label("var", "", name, label_mode))
    return vid


def _project(
    node: Node,
    builder: _GraphBuilder,
    *,
    parent: str | None,
    role: str,
    label_mode: str,
    index: int = 0,
) -> None:
    """Add ``node`` to the graph, linking it to ``parent`` with edge type ``role``.

    Every non-entity node becomes exactly one vertex attached to its structural
    parent, so containment is never skipped. Entities (variables and constants)
    are shared vertices instead, and attach with ``occurs_in`` -- which is what
    creates re-entrancy.
    """
    kind = node.kind

    def link(child_id: str, etype: str) -> None:
        if parent is not None and etype:
            builder.graph.add_edge(parent, child_id, etype=etype, index=index)

    if kind in BINDER_KINDS:
        vid = builder.add(
            builder.fresh("b"),
            ntype="binder", quant=kind, name=node.label, src=node.src,
            wl=_wl_label("binder", kind, node.label, label_mode),
        )
        link(vid, role or "body")
        var = builder.add(
            builder.fresh("v"),
            ntype="var", name=node.label, src=node.src,
            wl=_wl_label("var", "", node.label, label_mode),
        )
        builder.graph.add_edge(vid, var, etype="binds")
        # Children are (domain, body) for Forall/Exists/Lambda and
        # (type, value, body) for Let. Domains sit outside the new scope and
        # attach to this binder, not to any enclosing proposition.
        *before, body = node.children if node.children else (None,)
        for part in before:
            if part is not None:
                _project(part, builder, parent=vid, role="domain",
                         label_mode=label_mode)
        builder.scopes.append({node.label: var})
        if body is not None:
            _project(body, builder, parent=vid, role="body",
                     label_mode=label_mode)
        builder.scopes.pop()
        return

    if kind in CONNECTIVE_KINDS or kind in {"Rel", "Op", "App"}:
        symbol = node.label or kind
        ntype = "prop" if (kind in CONNECTIVE_KINDS or kind == "Rel") else "term"
        vid = builder.add(
            builder.fresh("p"),
            ntype=ntype, symbol=symbol, src=node.src,
            wl=_wl_label(ntype, symbol, "", label_mode),
        )
        link(vid, role or "body")
        for index, child in enumerate(node.children):
            _project(child, builder, parent=vid, role="arg",
                     index=index, label_mode=label_mode)
        return

    if kind == "TypeClass":
        vid = builder.add(
            builder.fresh("t"),
            ntype="class", symbol=node.label, src=node.src,
            wl=_wl_label("class", node.label, "", label_mode),
        )
        link(vid, role or "body")
        # A typeclass constrains the variables among its arguments: this is how
        # "[InnerProductSpace R E]" attaches to E, i.e. how the FL side encodes
        # "let E be a Hilbert space". The edge runs variable -> constraint to keep
        # the orientation invariant above.
        for child in node.children:
            if child.kind == "Var":
                builder.graph.add_edge(
                    _entity(builder, child.label, child.src, label_mode), vid,
                    etype="constrained_by",
                )
            else:
                _project(child, builder, parent=vid, role="arg",
                         label_mode=label_mode)
        return

    if kind == "Var":
        vid = _entity(builder, node.label, node.src, label_mode)
        if parent is not None:
            builder.occur(vid, parent)
        return

    if kind == "Const":
        vid = f"c:{node.label}"
        if vid not in builder.graph:
            builder.add(vid, ntype="const", symbol=node.label, src=node.src,
                        wl=_wl_label("const", node.label, "", label_mode))
        if parent is not None:
            builder.occur(vid, parent)
        return

    if kind in {"Unknown", "Lit", "Hole", "Truncated", "Ascribe", "Group"}:
        ntype = "unknown" if kind == "Unknown" else kind.lower()
        vid = builder.add(
            builder.fresh("u"),
            ntype=ntype, symbol=node.label, src=node.src,
            wl=_wl_label(ntype, node.label if kind != "Unknown" else "", "", label_mode),
        )
        link(vid, role or "body")
        for index_, child in enumerate(node.children):
            _project(child, builder, parent=vid, role="arg",
                     index=index_, label_mode=label_mode)
        return

    raise IRError(f"no projection rule for node kind {kind!r}")


def graph_summary(graph: nx.DiGraph) -> dict[str, int]:
    """Vertex/edge counts by type, for reports and as structural features."""
    summary: dict[str, int] = {
        "vertices": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
    }
    for _, data in graph.nodes(data=True):
        key = f"v_{data.get('ntype', 'other')}"
        summary[key] = summary.get(key, 0) + 1
    for _, _, data in graph.edges(data=True):
        key = f"e_{data.get('etype', 'other')}"
        summary[key] = summary.get(key, 0) + 1
    # Re-entrancy is the property that makes this a graph rather than a tree:
    # entities used at more than one site. Counted over ``occurs_in`` edges
    # specifically, since a binder's ``binds`` edge is not a use.
    summary["reentrant"] = sum(
        1 for _, data in graph.nodes(data=True)
        if data.get("ntype") in {"var", "const"} and data.get("uses", 0) > 1
    )
    summary["free_vars"] = sum(
        1 for _, data in graph.nodes(data=True) if data.get("free")
    )
    return summary
