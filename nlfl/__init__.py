"""Principled comparison of natural-language and formal-language statements.

Both a LaTeX blueprint statement and a Lean declaration are parsed into the
shared IR of :mod:`nlfl.ir`, regularized against the canonical symbol table in
:mod:`nlfl.vocab`, and then compared with rule-based and structural metrics.
Everything here is deterministic and rule-based; no language models are used.
"""

from . import ir, vocab
from .ir import IRError, Node, dependency_graph, skeleton

__all__ = ["IRError", "Node", "dependency_graph", "ir", "skeleton", "vocab"]
