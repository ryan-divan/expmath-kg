r"""Blueprint statement to Lean declaration matching, as entropic partial optimal
transport with dustbins.

Given a Neo4j database name, propose `:FORMALIZES` edges and write them back:

    python -m sinkhorn.run --database carleson            # dry run
    python -m sinkhorn.run --database carleson --write

See `sinkhorn/README.md` for the method, the numbers, and what it does badly.
"""

from . import config  # noqa: F401

__all__ = ["config", "db", "icm", "prepare", "score", "transport"]
