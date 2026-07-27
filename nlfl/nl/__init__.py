"""Natural-language (LaTeX blueprint) side of the comparison.

Submodules are exported rather than their individual functions: ``segment`` is
both a module and a function name, and re-exporting the function would shadow the
module for every consumer.
"""

from . import cnl, depparse, mathlex, segment
from .cnl import Clause, CnlParse, from_content

__all__ = ["Clause", "CnlParse", "cnl", "depparse", "from_content", "mathlex",
           "segment"]
