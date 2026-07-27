"""Resolving natural-language terms against formal vocabulary."""

from .nameindex import Candidate, Grounder, NameIndex, build, ground_tree

__all__ = ["Candidate", "Grounder", "NameIndex", "build", "ground_tree"]
