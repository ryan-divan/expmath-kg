"""Lower a lean-kg ``type_syntax`` record into the shared IR, minus the plumbing.

``type_syntax`` is an elaborated term, so it carries every instance argument and
typeclass projection the elaborator inserted. Measured over the 949-pair corpus,
42.7% of its ``global`` nodes are such plumbing, and the trees average 1461 nodes
(max 43,387). Pruning them brings the average to 204 (max 1,758) -- a 7.2x mean
reduction -- without losing anything a human reader would see.

Two things are deliberately *not* discarded:

*Instance binders* become :class:`~nlfl.ir.Node` ``TypeClass`` constraints rather
than vanishing. ``[NormedAddCommGroup E] [InnerProductSpace R E] [CompleteSpace E]``
is how Lean says "let E be a Hilbert space", which is exactly the content the
natural-language side states explicitly. Dropping it would delete half the
comparison.

*The binder telescope itself*, because 58% of statements in this corpus use a
variable bound only in a section ``variable`` line, invisible in the source text.
The telescope is the only place those binders can be recovered from.

Usage:
    from nlfl.fl import telescope
    tel = telescope.from_type_syntax(json.loads(props["type_syntax"]))
    tel.binders          # includes section variables
    tel.goal             # the conclusion, as an ir.Node
    tel.as_tree()        # binders re-applied over the goal
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from informalization.rules import display_binder_name
from informalization.surface import SurfaceExpr, parse_surface

from .. import ir, vocab
from ..ir import Node

# ---------------------------------------------------------------------------
# What counts as plumbing
#
# Every pattern here was chosen from measured frequencies over the corpus, not
# from taste. The top offenders are typeclass projections such as
# ``MetricSpace.toPseudoMetricSpace`` (33,432 occurrences) and instance constants
# such as ``Real.instRCLike`` (18,799).
# ---------------------------------------------------------------------------

_PROJECTION = re.compile(r"\.to[A-Z]")
_INTERNAL = re.compile(r"\._(proof|eq|simp|sizeOf|unsafe)")


def is_noise(name: str) -> bool:
    """True for elaborator plumbing that a human reader never sees.

    Covers typeclass projection chains (``NormedField.toField``), instance
    constants (``instOfNatNat``, ``Real.instRCLike``) and compiler-internal
    auxiliary declarations (``PiLp.innerProductSpace._proof_1``).
    """
    if _PROJECTION.search(name) or _INTERNAL.search(name):
        return True
    short = name.rsplit(".", 1)[-1]
    return short.startswith("inst") or ".inst" in name


# Heads that are pure plumbing around a meaningful argument. Each maps to the
# index of the argument to keep, or to a rewrite handled explicitly below.
# ``DFunLike.coe f x`` is bundled-morphism application, so it becomes real
# application; ``Nat.cast n`` is a coercion whose only content is ``n``.
_TRANSPARENT_LAST_ARG = frozenset({
    "Nat.cast", "Int.cast", "Rat.cast", "NNRat.cast",
    "IsROrC.ofReal", "RCLike.ofReal",
})
_COERCED_APPLICATION = frozenset({"DFunLike.coe", "FunLike.coe", "SetLike.coe"})


@dataclass(frozen=True)
class Binder:
    """One entry of the declaration's telescope."""

    name: str
    info: str  # default | implicit | strictImplicit | instImplicit
    domain: Node
    is_instance: bool
    anchor: str = ""

    @property
    def is_explicit(self) -> bool:
        return self.info == "default"


@dataclass
class Telescope:
    """A declaration's binders plus its conclusion, both already in the IR."""

    binders: tuple[Binder, ...]
    goal: Node
    stats: dict[str, int] = field(default_factory=dict)

    def names(self) -> tuple[str, ...]:
        return tuple(b.name for b in self.binders)

    def instance_constraints(self) -> tuple[Node, ...]:
        """The ``TypeClass`` nodes, i.e. the "let E be a Hilbert space" content."""
        return tuple(b.domain for b in self.binders if b.is_instance)

    def as_tree(self, *, src: str = "fl:telescope") -> Node:
        """Re-apply the binders over the goal to get one comparable tree.

        Instance binders are emitted as ``TypeClass`` conjuncts rather than
        binders, since they constrain an already-introduced variable rather than
        introducing one.
        """
        body = self.goal
        for binder in reversed(self.binders):
            if binder.is_instance:
                body = Node("And", "", (binder.domain, body), src=src)
            else:
                body = Node("Forall", binder.name,
                            (binder.domain, body), src=src, anchor=binder.anchor)
        return body


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------


class _Converter:
    """Walks a validated surface tree, emitting IR and counting what it drops.

    ``stack`` holds binder names innermost-first so that ``bvar`` de Bruijn
    indices resolve to names. Pruned binders are still pushed, because the
    indices in the surviving subtrees were assigned against the full telescope.
    """

    def __init__(self, src: str) -> None:
        self.src = src
        self.stack: list[str] = []
        self.stats: dict[str, int] = {
            "nodes_in": 0, "pruned": 0, "unwrapped": 0,
            "truncated": 0, "unresolved_bvar": 0,
        }

    # -- helpers -----------------------------------------------------------

    def _bvar_name(self, idx: int) -> str | None:
        if 0 <= idx < len(self.stack):
            return self.stack[len(self.stack) - 1 - idx]
        self.stats["unresolved_bvar"] += 1
        return None

    def _head_name(self, node: SurfaceExpr) -> str | None:
        if node.tag == "global":
            return str(node.data.get("name", ""))
        return None

    # -- main dispatch -----------------------------------------------------

    def convert(self, node: SurfaceExpr) -> Node | None:
        """Return the IR node, or None if the whole subtree is plumbing."""
        self.stats["nodes_in"] += 1
        tag = node.tag
        handler = getattr(self, f"_on_{tag}", None)
        if handler is None:
            # parse_surface already rejected unknown tags, so this means the
            # schema grew a tag we have no rule for. Fail loudly.
            raise ir.IRError(f"no telescope rule for surface tag {tag!r}")
        return handler(node)

    # -- leaves ------------------------------------------------------------

    def _on_global(self, node: SurfaceExpr) -> Node | None:
        name = str(node.data.get("name", ""))
        if is_noise(name):
            self.stats["pruned"] += 1
            return None
        canonical = vocab.from_lean(name)
        if canonical is not None:
            symbol = vocab.BY_NAME[canonical]
            kind = {"relation": "Rel", "connective": "Op",
                    "quantifier": "Op"}.get(symbol.category, "Const")
            if symbol.category in {"arith", "setop", "bigop"}:
                kind = "Op"
            return Node(kind, canonical, (), src=self.src, anchor=node.path)
        # A genuine domain-specific constant. Kept under its full name so the
        # grounding stage can match it against natural-language terms.
        return Node("Const", name, (), src=self.src, anchor=node.path)

    def _on_ident(self, node: SurfaceExpr) -> Node:
        return Node("Var", str(node.data.get("name", "")), (),
                    src=self.src, anchor=node.path)

    def _on_bvar(self, node: SurfaceExpr) -> Node:
        name = self._bvar_name(int(node.data.get("idx", -1)))
        if name is None:
            return Node("Hole", "", (), src=self.src, anchor=node.path)
        return Node("Var", name, (), src=self.src, anchor=node.path)

    def _on_sort(self, node: SurfaceExpr) -> Node:
        return Node("Const", "Type", (), src=self.src, anchor=node.path)

    def _on_lit_nat(self, node: SurfaceExpr) -> Node:
        return Node("Lit", str(node.data.get("value", "")), (),
                    src=self.src, anchor=node.path)

    def _on_lit_str(self, node: SurfaceExpr) -> Node:
        return Node("Lit", str(node.data.get("value", "")), (),
                    src=self.src, anchor=node.path)

    def _on_mvar(self, node: SurfaceExpr) -> Node:
        return Node("Hole", "", (), src=self.src, anchor=node.path)

    def _on_truncated(self, node: SurfaceExpr) -> Node:
        # 64 of 949 corpus pairs hit the exporter's depth cap. Represented
        # explicitly so downstream code can exclude or flag them rather than
        # treating a truncated tree as a complete one.
        self.stats["truncated"] += 1
        return Node("Truncated", str(node.data.get("reason", "")), (),
                    src=self.src, anchor=node.path)

    def _on_proj(self, node: SurfaceExpr) -> Node | None:
        inner = self.convert(node.child("expr"))
        label = f"{node.data.get('type_name', '')}.{node.data.get('idx', 0)}"
        if inner is None:
            return None
        return Node("Op", label, (inner,), src=self.src, anchor=node.path)

    # -- composites --------------------------------------------------------

    def _on_app(self, node: SurfaceExpr) -> Node | None:
        fn = node.data["fn"]
        args = list(node.data["args"])
        head = self._head_name(fn)

        if head is not None:
            if is_noise(head):
                self.stats["pruned"] += 1
                return None
            if head == "OfNat.ofNat":
                # (type, numeral, instance) -> the numeral itself.
                self.stats["unwrapped"] += 1
                for arg in args:
                    if arg.tag == "lit_nat":
                        return self._on_lit_nat(arg)
                return Node("Lit", "0", (), src=self.src, anchor=node.path)
            if head in _COERCED_APPLICATION and len(args) >= 2:
                # Bundled-morphism application: only the last two arguments are
                # the function and its argument; the rest are types/instances.
                self.stats["unwrapped"] += 1
                target = self.convert(args[-2])
                value = self.convert(args[-1])
                kept = tuple(c for c in (target, value) if c is not None)
                if not kept:
                    return None
                return Node("App", "", kept, src=self.src, anchor=node.path)
            if head in _TRANSPARENT_LAST_ARG and args:
                self.stats["unwrapped"] += 1
                return self.convert(args[-1])

        converted_head = self.convert(fn)
        converted_args = [self.convert(arg) for arg in args]
        kept = tuple(a for a in converted_args if a is not None)
        self.stats["pruned"] += sum(1 for a in converted_args if a is None)

        if converted_head is None:
            self.stats["pruned"] += 1
            return None

        # The elaborator encodes existentials as `Exists (fun v => body)`, which
        # would otherwise surface as an opaque application wrapping a lambda and
        # pollute the quantifier skeleton with a spurious lambda.
        if converted_head.label in {"Exists", "ExistsUnique"}:
            folded = _fold_existential(converted_head.label, kept,
                                       self.src, node.path)
            if folded is not None:
                return folded

        # A canonical relation or operator applied to its operands becomes that
        # relation directly, so `LE.le _ _ x y` reads as `Le(x, y)` rather than a
        # nest of applications.
        if converted_head.kind in {"Rel", "Op"} and converted_head.label:
            operands = self._relation_operands(converted_head.label, kept)
            return Node(converted_head.kind, converted_head.label, operands,
                        src=self.src, anchor=node.path)

        if not kept:
            return converted_head
        return Node("App", "", (converted_head, *kept), src=self.src, anchor=node.path)

    def _relation_operands(self, canonical: str, kept: tuple[Node, ...]) -> tuple[Node, ...]:
        """Trim implicit type arguments and normalize operand order.

        Elaborated relations carry their carrier type first, so ``Le`` arrives as
        ``(alpha, inst, x, y)`` with the instance already pruned. We keep the
        trailing operands matching the symbol's arity. ``Membership.mem`` also
        receives container-then-element in this schema, so it is flipped to the
        conventional (element, container).
        """
        symbol = vocab.BY_NAME.get(canonical)
        arity = symbol.arity if symbol else None
        operands = kept
        if arity is not None and arity > 0 and len(kept) > arity:
            operands = kept[-arity:]
        if canonical == "Mem" and len(operands) == 2:
            operands = (operands[1], operands[0])
        return operands

    def _on_op(self, node: SurfaceExpr) -> Node | None:
        glyph = str(node.data.get("op", ""))
        raw_args = list(node.data["args"])

        if glyph == "→" and len(raw_args) == 2:
            # A surface arrow is an anonymous ``forall`` in the underlying term,
            # so it occupies a de Bruijn slot. Failing to push here shifts every
            # index in the right-hand side by one -- which is what silently
            # turned `x : N -> N -> E` into a hole.
            domain = self.convert(raw_args[0])
            self.stack.append("_")
            try:
                body = self.convert(raw_args[1])
            finally:
                self.stack.pop()
            kept = tuple(a for a in (domain, body) if a is not None)
            self.stats["pruned"] += sum(1 for a in (domain, body) if a is None)
            return Node("Op", "Arrow", kept, src=self.src, anchor=node.path)

        args = [self.convert(arg) for arg in raw_args]
        kept = tuple(a for a in args if a is not None)
        self.stats["pruned"] += sum(1 for a in args if a is None)
        canonical = vocab.from_glyph(glyph)
        if canonical is None:
            return Node("Unknown", glyph, kept, src=self.src, anchor=node.path)
        if canonical in ir.CONNECTIVE_KINDS:
            return Node(canonical, "", kept, src=self.src, anchor=node.path)
        symbol = vocab.BY_NAME[canonical]
        kind = "Rel" if symbol.category == "relation" else "Op"
        return Node(kind, canonical, kept, src=self.src, anchor=node.path)

    def _on_binder(self, node: SurfaceExpr) -> Node | None:
        kind = "Forall" if node.data["kind"] == "forall" else "Lambda"
        raw = str(node.data.get("name", "_"))
        name = _binder_name(raw, len(self.stack))
        info = str(node.data["binder_info"])
        domain = self.convert(node.child("domain"))
        self.stack.append(name)
        try:
            body = self.convert(node.child("body"))
        finally:
            self.stack.pop()
        if body is None:
            return None
        if _is_instance_binder(raw, info):
            # Keep the constraint, drop the binder: it names nothing a reader
            # would refer to, but it says what structure the carrier carries.
            constraint = _as_typeclass(domain, self.src, node.path)
            if constraint is None:
                return body
            return Node("And", "", (constraint, body), src=self.src, anchor=node.path)
        children = (domain, body) if domain is not None else (body,)
        return Node(kind, name, children, src=self.src, anchor=node.path)

    def _on_let(self, node: SurfaceExpr) -> Node | None:
        raw = str(node.data.get("name", "_"))
        name = _binder_name(raw, len(self.stack))
        decl_type = self.convert(node.child("decl_type"))
        value = self.convert(node.child("value"))
        self.stack.append(name)
        try:
            body = self.convert(node.child("body"))
        finally:
            self.stack.pop()
        if body is None:
            return None
        children = tuple(c for c in (decl_type, value, body) if c is not None)
        return Node("Let", name, children, src=self.src, anchor=node.path)


def _fold_existential(
    canonical: str, operands: tuple[Node, ...], src: str, anchor: str
) -> Node | None:
    """Turn ``Exists(alpha, Lambda[v](alpha, body))`` into ``Exists[v](alpha, body)``.

    Returns None when no lambda operand is present, in which case the caller
    keeps the plain application -- a partially applied ``Exists`` is unusual but
    must not be silently reshaped.
    """
    for index, operand in enumerate(operands):
        if operand.kind != "Lambda":
            continue
        # The lambda's own domain is the authoritative binder type; the
        # existential's separate type argument is the same thing repeated.
        if len(operand.children) == 2:
            domain, body = operand.children
        elif operand.children:
            domain, body = None, operand.children[-1]
        else:
            continue
        if domain is None:
            others = [o for i, o in enumerate(operands) if i != index]
            domain = others[0] if others else Node("Hole", "", (), src=src)
        return Node(canonical, operand.label, (domain, body), src=src, anchor=anchor)
    return None


def _is_instance_binder(raw_name: str, info: str) -> bool:
    return info == "instImplicit" or raw_name.startswith("inst")


def _binder_name(raw: str, depth: int) -> str:
    """Readable, unique-per-depth name for a binder.

    ``display_binder_name`` collapses every hygienic instance binder to the same
    string, which would let two instance binders shadow each other in the de
    Bruijn stack and misresolve an index. Anonymous binders are therefore
    suffixed with their depth.
    """
    name = display_binder_name(raw, depth)
    if name.startswith("inst") or name in {"_", ""}:
        return f"{name or 'x'}{depth}"
    return name


def _as_typeclass(domain: Node | None, src: str, anchor: str) -> Node | None:
    """Reshape an instance binder's domain into a ``TypeClass`` node."""
    if domain is None:
        return None
    if domain.kind in {"Const", "Op", "Rel"} and domain.label:
        return Node("TypeClass", domain.label, (), src=src, anchor=anchor)
    if domain.kind == "App" and domain.children:
        head, *rest = domain.children
        if head.label:
            return Node("TypeClass", head.label, tuple(rest), src=src, anchor=anchor)
    if domain.kind == "TypeClass":
        return domain
    return Node("TypeClass", "", (domain,), src=src, anchor=anchor)


def from_type_syntax(
    obj: Any,
    *,
    src: str = "fl:telescope",
    stop_at_lambda: bool = True,
) -> Telescope:
    """Parse and lower a ``type_syntax`` record into a :class:`Telescope`.

    ``obj`` is the decoded JSON (lean-kg stores it double-encoded, so callers
    typically pass ``json.loads(props["type_syntax"])``). Validation is delegated
    to ``informalization.surface.parse_surface``, which fails loudly on an
    unrecognized tag and supplies the JSONPath used as each node's anchor.
    """
    surface = obj if isinstance(obj, SurfaceExpr) else parse_surface(obj)
    converter = _Converter(src)
    binders: list[Binder] = []

    current = surface
    while current.tag == "binder" and (
        current.data["kind"] == "forall" or not stop_at_lambda
    ):
        raw = str(current.data.get("name", "_"))
        name = _binder_name(raw, len(converter.stack))
        info = str(current.data["binder_info"])
        domain = converter.convert(current.child("domain"))
        is_instance = _is_instance_binder(raw, info)
        if is_instance:
            constraint = _as_typeclass(domain, src, current.path)
            if constraint is not None:
                binders.append(Binder(name, info, constraint, True, current.path))
        elif domain is not None:
            binders.append(Binder(name, info, domain, False, current.path))
        else:
            binders.append(Binder(name, info, Node("Hole", "", (), src=src),
                                  False, current.path))
        # Pushed even when the binder is dropped from the output: the de Bruijn
        # indices in the remaining subtrees were assigned against the full chain.
        converter.stack.append(name)
        current = current.child("body")

    goal = converter.convert(current)
    if goal is None:
        goal = Node("Hole", "", (), src=src, anchor=current.path)

    stats = dict(converter.stats)
    stats["binders"] = len(binders)
    stats["instance_binders"] = sum(1 for b in binders if b.is_instance)
    return Telescope(tuple(binders), goal, stats)
