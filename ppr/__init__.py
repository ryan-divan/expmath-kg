"""Recreating a blueprint's formalisation edges: which Lean declaration formalises
each natural-language statement.

The retrieval path is the PPR slide's -- semantic top-k, weighted seed
distribution, sparse personalised PageRank, merge and rerank -- over a
declaration graph wired by source order, shared dependencies, embedding
similarity and name tokens (:mod:`ppr.features`), not by the dependency graph.

What the measurements say, in one line each:

* PPR does not help as a *reranker* of a top-20: with `1/rank` seeds the walk
  re-reports the retriever, and with uniform seeds it is monotonically wrong.
* PPR does help as a *candidate generator* on projects whose retrieval is not
  saturated, and as a *cluster expander* around an assignment
  (:mod:`ppr.assign`).
* The two things that beat the cosine at top-1 are global assignment
  (:mod:`ppr.hungarian`) and the kind-agreement prior (:mod:`ppr.prior`);
  together they cut pooled GED@1 by 12.5%.

Entry point: ``python -m ppr.evaluate --anchors hungarian``.
"""

from .assign import local_expand, mass_expand, ppr_expand, seed_at, set_metrics
from .graph import sequence_graph, transition_matrix
from .hungarian import anchors as hungarian_anchors
from .order import load_order
from .prior import apply as apply_prior
from .search import Config, build_graph, expand, pagerank, search_all

__all__ = ["Config", "search_all", "build_graph", "expand", "pagerank",
           "sequence_graph", "transition_matrix", "load_order",
           "hungarian_anchors", "apply_prior",
           "local_expand", "ppr_expand", "mass_expand", "seed_at", "set_metrics"]
