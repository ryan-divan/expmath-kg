"""Formal-language (Lean) side of the comparison."""

from .decl import Declaration, from_properties, resolve_names
from .parse import ParseError, StatementParse, parse_statement, statement_text
from .telescope import Binder, Telescope, from_type_syntax, is_noise

__all__ = [
    "Binder", "Declaration", "ParseError", "StatementParse", "Telescope",
    "from_properties", "from_type_syntax", "is_noise", "parse_statement",
    "resolve_names", "statement_text",
]
