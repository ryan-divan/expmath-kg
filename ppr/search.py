r"""The searching pipeline from the slide, on the sequence graph.

    a) retrieve the semantic top-k by embedding search
    b) use them as query-specific graph anchors
    c) construct a weighted seed distribution s by Reranker first
    d) run sparse personalised PageRank   p <- r s + (1 - r) p P,   r = 0.15
    e) select the top-N graph nodes
    f) merge and rerank the union        S = S_rerank + a * S_z-rank,  a = 0.005

Rows are blueprint statements, columns are Lean declarations, `cos` is the
matrix between them (`export/<project>.npz`), and the graph is source order over
the columns -- predecessor and successor, not dependencies (:mod:`ppr.graph`).

## Step (c) has no separate reranker

Laplacian smoothing over the same graph was tried and lost to the raw cosine at
every strength on both dev projects, monotonically, so `S_rerank` here **is**
the score matrix. That is a result about this graph rather than a
simplification: consecutive declarations share a topic, but only one of them is
the formalisation, so any averaging along the chain moves score onto nodes that
are certainly wrong. What *does* beat the cosine is a different anchor ordering
(:mod:`ppr.hungarian`) and a structural prior on the matrix (:mod:`ppr.prior`).

## The three choices the slide leaves open

**Seed weights.** The cosine is a bad weight: a row's scale moves with how long
and generic the statement is, so 0.62 as a row's best hit and 0.62 as its
twentieth are not comparable. `export_matrices.py` argues this already and
stores reciprocal ranks for it, so the default is the same -- `1 / rank` over
the anchors, normalised, scale-free, no temperature to pick. `--seed prop` and
`--seed softmax` are the alternatives.

**Dangling mass.** A module with one kept declaration is an isolated node with
nowhere to walk. Its mass returns to `s` rather than spreading uniformly:
uniform spreading hands probability to every declaration in the project --
47000 of them on equational-theories -- and swamps the signal.

**`S_z-rank`.** Read literally: the z-score, over the merged union, of the
negated PPR *rank*. Rank rather than mass because PPR mass on a path graph is
long-tailed enough that one node can turn a z-score into a one-hot, and because
ranks survive the projects' differing scales. `--fusion mass` z-scores `log p`.

Nothing is fitted: `r = 0.15` and `alpha = 0.005` are the slide's, `k = 20` is
the user's, `N = 100` is a round number fixed before any evaluation ran.
"""

import time
from dataclasses import dataclass, field

import numpy as np

from .graph import sequence_graph, transition_matrix


@dataclass
class Config:
    """Every knob, with the defaults the method is claimed at."""

    #: (a) semantic anchors per query, and where they come from:
    #: cosine (per-row top-k) | hungarian (global assignment, ppr.hungarian).
    top_k: int = 20
    anchor_source: str = "cosine"
    hungarian_mode: str = "perrow"
    #: What plays `S_rerank` in step (f): the cosine, or the anchor ordering as
    #: a reciprocal rank. Hungarian anchors carry their information *in the
    #: order*, so scoring their union by cosine throws the assignment away and
    #: reproduces the cosine result exactly. `auto` means cosine for cosine
    #: anchors and anchor_rank for hungarian.
    base_score: str = "auto"
    #: Weight of the kind-agreement prior on the score matrix (ppr.prior).
    #: 0 disables it.
    kind_weight: float = 0.02
    #: (e) graph nodes taken from the walk.
    top_n: int = 100
    #: (c) anchor weighting: rr | uniform | prop | softmax.
    seed: str = "rr"
    softmax_temp: float = 0.05
    #: (d) restart probability and the walk's stopping rule.
    restart: float = 0.15
    ppr_iters: int = 50
    ppr_tol: float = 1e-8
    #: (f) fusion weight and what gets z-scored: rank | mass.
    alpha: float = 0.005
    fusion: str = "rank"
    #: graph shape -- see ppr.graph.
    direction: str = "both"
    gap_decay: float = 0.0
    max_gap: int = 0
    #: Edge features and their weights -- see ppr.features. A feature with
    #: weight 0 is not built at all.
    features: dict = field(default_factory=lambda: {
        "direct": 1.0, "overlap": 1.0, "embedding": 1.0,
        "containment": 1.0, "keyword": 1.0, "proximity": 1.0})
    feature_top_m: int = 10
    dep_field: str = "combined"
    dep_min_shared: int = 2
    dep_metric: str = "count"

    def describe(self):
        return (f"k={self.top_k}/{self.anchor_source} N={self.top_n} seed={self.seed} "
                f"r={self.restart} alpha={self.alpha} fusion={self.fusion} "
                f"dir={self.direction}"
                + (f" gap_decay={self.gap_decay}" if self.gap_decay else "")
                + (f" max_gap={self.max_gap}" if self.max_gap else "")
                + f" base={self.base_score} kind={self.kind_weight:g}"
                + " feat=" + ",".join(f"{k}:{v:g}" for k, v in self.features.items()
                                      if v)
                + f" top_m={self.feature_top_m}")


def base_scorer(cos, anchors, cfg=Config()):
    """`S_rerank` for a union of candidates, as a function `(i, union) -> array`.

    Shared by :func:`search_all` and :func:`sweep_alpha` so the two cannot drift:
    scoring the union by raw cosine silently discards a Hungarian ordering --
    an assignment's entire content is its order -- and reproduces the cosine
    result exactly. That bug is easy to write twice.
    """
    use_rank = (cfg.base_score == "anchor_rank"
                or (cfg.base_score == "auto" and cfg.anchor_source != "cosine"))
    if cfg.base_score not in ("auto", "cosine", "anchor_rank"):
        raise ValueError(f"base_score must be auto, cosine or anchor_rank, "
                         f"not {cfg.base_score!r}")
    if not use_rank:
        return lambda i, union: cos[i, union]
    at = [{int(c): j for j, c in enumerate(a)} for a in anchors]
    return lambda i, union: np.array(
        [1.0 / (1.0 + at[i][int(c)]) if int(c) in at[i] else 0.0 for c in union])


def build_anchors(cos, cfg=Config()):
    """Query anchors, best-first, from whichever source `cfg` names.

    `cosine` is each row's own top-k. `hungarian` is k rounds of global
    assignment (:mod:`ppr.hungarian`): a candidate set that depends on what
    every *other* statement claims, and so is not a function of this row's
    cosine order -- the only anchor ordering here that can disagree with the
    retriever for a reason.
    """
    cos = np.asarray(cos, dtype=np.float64)
    k = min(cfg.top_k, cos.shape[1])
    if cfg.anchor_source == "cosine":
        part = np.argpartition(-cos, k - 1, axis=1)[:, :k]
        return [c[np.argsort(-cos[i, c], kind="stable")] for i, c in enumerate(part)]
    if cfg.anchor_source == "hungarian":
        from .hungarian import anchors as hungarian_anchors
        return hungarian_anchors(cos, k=k, mode=cfg.hungarian_mode)
    raise ValueError(
        f"anchor_source must be cosine or hungarian, not {cfg.anchor_source!r}")


def seed_vector(anchors, scores, n, how="rr", temp=0.05):
    """A distribution over `n` nodes supported on `anchors`, best-first.

    Sums to 1, or is all-zero when there are no anchors -- which the caller must
    read as "no walk to run".
    """
    s = np.zeros(n, dtype=np.float64)
    if len(anchors) == 0:
        return s
    if how == "rr":
        w = 1.0 / np.arange(1.0, len(anchors) + 1.0)
    elif how == "uniform":
        # Deliberately throws the retriever's ordering away. With `rr` the seed
        # vector *is* the cosine ranking, so the walk re-reports it and the
        # fusion term carries nothing new -- measured at Spearman 0.71-0.83
        # against cosine rank, and for some features the top anchor never
        # changes at all. Uniform seeds ask the graph a question it can answer
        # independently: of these k, which is most central?
        w = np.ones(len(anchors))
    elif how == "prop":
        w = np.clip(scores[anchors], 0.0, None)
        if w.sum() <= 0:                       # every anchor at or below zero
            w = np.ones(len(anchors))
    elif how == "softmax":
        z = scores[anchors] / max(temp, 1e-9)
        w = np.exp(z - z.max())
    else:
        raise ValueError(
            f"seed must be rr, uniform, prop or softmax, not {how!r}")
    s[anchors] = w / w.sum()
    return s


def pagerank(seeds, P, dangling, restart=0.15, iters=50, tol=1e-8):
    """`p <- r s + (1 - r) p P`, for a batch of seed distributions.

    `seeds` is `(n, b)`, one column per query; `P` is row-stochastic. Mass on
    `dangling` rows would vanish, so it is returned to `s`. Stops when every
    column moves less than `tol` in L1. Returns `(p, iterations_used)`.
    """
    if not 0 < restart <= 1:
        raise ValueError(f"restart must be in (0, 1], got {restart}")
    Pt = P.T.tocsr()
    d = dangling.astype(np.float64)[:, None]
    p = seeds.copy()
    used = 0
    for step in range(iters):
        lost = (d * p).sum(axis=0)             # mass sitting on dead ends
        nxt = restart * seeds + (1.0 - restart) * (Pt @ p + seeds * lost)
        delta = np.abs(nxt - p).sum(axis=0).max()
        p = nxt
        used = step + 1
        if delta < tol:
            break
    return p, used


def zscore(v):
    """Zero mean, unit variance; all-zero if the input is constant."""
    v = np.asarray(v, dtype=np.float64)
    sd = v.std()
    return (v - v.mean()) / sd if sd > 1e-12 else np.zeros_like(v)


@dataclass
class Result:
    """One project's run: ranked columns per query, plus what produced them."""

    ranking: list = field(default_factory=list)      # per query, columns best-first
    scores: list = field(default_factory=list)       # the fused score, aligned
    baseline: np.ndarray = None                      # cosine argsort, for comparison
    stats: dict = field(default_factory=dict)


def search_all(cos, A, cfg=Config(), progress=None, rerank=None):
    """Run the whole pipeline for every row of `cos`.

    `cos` is `(queries, declarations)`, `A` the adjacency over declarations.
    `ranking[i]` is query `i`'s merged candidate union, best-first under the
    fused score.

    `rerank`, when given, is one `{column: score}` per query from
    :mod:`ppr.rerank`. It replaces the cosine in both places the slide says a
    reranker belongs: the anchors are *ordered* by it before the seeds are taken
    (step c), and it is `S_rerank` in the fusion (step f). That matters for more
    than accuracy -- with `1/cosine-rank` seeds the walk merely re-reports the
    retriever, so the graph term is redundant by construction. A reranker
    ordering is not a function of the cosine, so the two finally disagree and
    the fusion has something to arbitrate.

    Union members the reranker never scored keep their place *below* every
    scored one, ordered among themselves by the walk: no score is invented for
    a candidate nobody looked at.
    """
    q, n = cos.shape
    if A.shape != (n, n):
        raise ValueError(f"graph is {A.shape} but there are {n} declarations")

    t0 = time.perf_counter()
    P, dangling = transition_matrix(A)
    cos = np.asarray(cos, dtype=np.float64)

    # (a, b) anchors: the semantic top-k, then ordered by whatever scores them.
    k = min(cfg.top_k, n)
    base_anchors = build_anchors(cos, cfg)
    anchors, rank_score = [], []
    for i, cand in enumerate(base_anchors):
        if rerank is None:
            # The source's own ordering stands. Re-sorting by cosine here would
            # silently discard a Hungarian assignment -- an assignment's entire
            # content is the order -- and reproduce the cosine result exactly.
            anchors.append(np.asarray(cand))
            rank_score.append(cos[i])
            continue
        # Absent from the reranker = never requested. Sorting it by cosine among
        # the scored ones would mix two scales, so it goes below all of them.
        score = np.full(n, -np.inf)
        floor = min(rerank[i].values()) if rerank[i] else 0.0
        for c in cand:
            score[c] = rerank[i].get(int(c), floor - 1.0)
        anchors.append(cand[np.argsort(-score[cand], kind="stable")])
        rank_score.append(score)

    # (c) seeds
    t1 = time.perf_counter()
    seeds = np.zeros((n, q), dtype=np.float64)
    for i in range(q):
        seeds[:, i] = seed_vector(anchors[i], rank_score[i], n,
                                  how=cfg.seed, temp=cfg.softmax_temp)

    # (d) the walk
    p, used = pagerank(seeds, P, dangling, restart=cfg.restart,
                       iters=cfg.ppr_iters, tol=cfg.ppr_tol)
    t_ppr = time.perf_counter() - t1

    # (e, f) select, merge, rerank
    base_for = base_scorer(cos, anchors, cfg)

    N = min(cfg.top_n, n)
    ranking, scores = [], []
    for i in range(q):
        walk = p[:, i]
        top_n = np.argpartition(-walk, N - 1)[:N] if N < n else np.arange(n)
        top_n = top_n[walk[top_n] > 0]                # never invent unreached nodes
        union = np.union1d(anchors[i], top_n)

        if cfg.fusion == "rank":
            # Rank inside the union, best-first, 1-based; z-score of its negation.
            order = np.argsort(-walk[union], kind="stable")
            rank = np.empty(len(union), dtype=np.float64)
            rank[order] = np.arange(1, len(union) + 1)
            graph_score = zscore(-rank)
        elif cfg.fusion == "mass":
            graph_score = zscore(np.log(np.maximum(walk[union], 1e-30)))
        else:
            raise ValueError(f"fusion must be rank or mass, not {cfg.fusion!r}")

        if rerank is None:
            fused = base_for(i, union) + cfg.alpha * graph_score
            order = np.argsort(-fused, kind="stable")
            ranking.append(union[order])
            scores.append(fused[order])
        else:
            scored = np.array([j for j, c in enumerate(union)
                               if int(c) in rerank[i]], dtype=np.int64)
            rest = np.setdiff1d(np.arange(len(union)), scored)
            base = np.array([rerank[i][int(union[j])] for j in scored])
            fused = base + cfg.alpha * graph_score[scored]
            head = scored[np.argsort(-fused, kind="stable")]
            tail = rest[np.argsort(-walk[union[rest]], kind="stable")]
            ranking.append(union[np.concatenate([head, tail])])
            scores.append(np.concatenate([
                np.sort(fused)[::-1],
                np.full(len(tail), -np.inf)]))
        if progress and (i + 1) % progress == 0:
            print(f"    {i + 1}/{q} queries", flush=True)

    total = time.perf_counter() - t0
    return Result(
        ranking=ranking, scores=scores,
        baseline=np.argsort(-cos, axis=1, kind="stable"),
        stats={"queries": q, "declarations": n, "ppr_iters": used,
               "seconds": total, "seconds_per_query": total / max(q, 1),
               "ppr_seconds": t_ppr,
               "mean_union": float(np.mean([len(r) for r in ranking]))})


def expand(cos, A, cfg=Config(), extra=20, gate=None):
    r"""PPR as a *candidate generator*: the anchors plus `extra` new declarations.

    This is the job PPR is actually good at here. Used as a reranker of a top-20
    it is inert -- with `1/rank` seeds the walk re-reports the retriever. Used to
    widen the candidate set it beats the embedding at the same total budget on
    every project whose retrieval is not already saturated.

    Two details make it work at a *small* budget, which is the only budget worth
    having:

    **Anchors are excluded before ranking.** Seed mass dominates its own node, so
    the walk's own top-N is mostly the anchors again; taking the top 20 of it
    adds almost nothing. Ranking only the non-anchor nodes means every slot buys
    a genuinely new candidate.

    **`gate`, when given, spends the budget where the retriever is unsure.** It
    is a per-query boolean; queries outside it get no expansion at all. Most
    statements are already answered at rank 1 and widening them is waste. On
    equational-theories, giving `extra=40` to the least-confident half reaches
    recall 0.512 at a mean budget of 39.9, against 0.481 for `extra=20`
    everywhere at mean budget 40.0 -- same cost, better recall.

    Returns `(candidates, stats)` with `candidates[i]` the anchor list followed
    by the new declarations, best-first by walk mass.
    """
    q, n = cos.shape
    if A.shape != (n, n):
        raise ValueError(f"graph is {A.shape} but there are {n} declarations")
    P, dangling = transition_matrix(A)
    cos = np.asarray(cos, dtype=np.float64)

    k = min(cfg.top_k, n)
    anchors = build_anchors(cos, cfg)
    seeds = np.zeros((n, q), dtype=np.float64)
    for i in range(q):
        seeds[:, i] = seed_vector(anchors[i], cos[i], n, how=cfg.seed,
                                  temp=cfg.softmax_temp)
    p, _ = pagerank(seeds, P, dangling, restart=cfg.restart,
                    iters=cfg.ppr_iters, tol=cfg.ppr_tol)

    out, sizes = [], []
    for i in range(q):
        m = extra if (gate is None or gate[i]) else 0
        if m <= 0:
            out.append(np.asarray(anchors[i]))
            sizes.append(len(anchors[i]))
            continue
        walk = p[:, i].copy()
        walk[anchors[i]] = -np.inf                 # only ever propose new nodes
        m = min(m, n - len(anchors[i]))
        new = np.argpartition(-walk, m - 1)[:m]
        new = new[walk[new] > 0]
        new = new[np.argsort(-walk[new], kind="stable")]
        out.append(np.concatenate([np.asarray(anchors[i]), new]))
        sizes.append(len(out[-1]))
    return out, {"mean_budget": float(np.mean(sizes)) if sizes else 0.0,
                 "anchors": k, "extra": extra}


def confidence_gate(cos, fraction=0.5):
    """The least-confident `fraction` of queries, by top1-minus-top2 cosine margin.

    Label-free: it asks how sharply the retriever preferred its winner, which is
    exactly the case where a second opinion is worth paying for.
    """
    cos = np.asarray(cos, dtype=np.float64)
    part = np.partition(cos, -2, axis=1)
    margin = part[:, -1] - part[:, -2]
    if fraction >= 1.0:
        return np.ones(len(margin), dtype=bool)
    cut = np.quantile(margin, fraction)
    return margin <= cut


def sweep_alpha(cos, A, cfg=Config(), alphas=(0.005,)):
    """Rankings at several fusion weights, from a single walk.

    Only step (f) depends on `alpha`; the anchors and the PageRank do not. So the
    expensive half runs once and the fusion is redone per `alpha`, which makes a
    sweep cost about as much as one run. Returns `{alpha: [ranking per query]}`.
    """
    q, n = cos.shape
    if A.shape != (n, n):
        raise ValueError(f"graph is {A.shape} but there are {n} declarations")
    P, dangling = transition_matrix(A)
    cos = np.asarray(cos, dtype=np.float64)

    k = min(cfg.top_k, n)
    anchors = build_anchors(cos, cfg)
    seeds = np.zeros((n, q), dtype=np.float64)
    for i in range(q):
        seeds[:, i] = seed_vector(anchors[i], cos[i], n, how=cfg.seed,
                                  temp=cfg.softmax_temp)
    p, _ = pagerank(seeds, P, dangling, restart=cfg.restart,
                    iters=cfg.ppr_iters, tol=cfg.ppr_tol)

    base_for = base_scorer(cos, anchors, cfg)
    N = min(cfg.top_n, n)
    out = {a: [] for a in alphas}
    for i in range(q):
        walk = p[:, i]
        top_n = np.argpartition(-walk, N - 1)[:N] if N < n else np.arange(n)
        top_n = top_n[walk[top_n] > 0]
        union = np.union1d(anchors[i], top_n)
        if cfg.fusion == "rank":
            order = np.argsort(-walk[union], kind="stable")
            rank = np.empty(len(union), dtype=np.float64)
            rank[order] = np.arange(1, len(union) + 1)
            graph_score = zscore(-rank)
        else:
            graph_score = zscore(np.log(np.maximum(walk[union], 1e-30)))
        base = base_for(i, union)
        for a in alphas:
            fused = base + a * graph_score
            out[a].append(union[np.argsort(-fused, kind="stable")])
    return out


def build_graph(order, cfg=Config(), project=None, verbose=True, want_parts=False):
    """The walk matrix `cfg` asks for.

    A weighted sum of the edge features in :mod:`ppr.features`, each scaled so a
    typical edge weighs about 1. Features are *added*, so a pair that is both
    consecutive in the source and built from the same lemmas gets both weights
    and the walk favours it over a pair that is only one of the two.

    With no `project` (or every weight zero) this falls back to the bare
    source-order graph, which needs nothing but the uids.
    """
    if project is None or not any(cfg.features.values()):
        A = sequence_graph(order["module"], order["position"],
                           gap_decay=cfg.gap_decay, max_gap=cfg.max_gap,
                           direction=cfg.direction)
        return (A.tocsr(), {}) if want_parts else A.tocsr()

    from .features import build
    A, parts = build(project, order, cfg.features, top_m=cfg.feature_top_m,
                     verbose=verbose, field=cfg.dep_field,
                     min_shared=cfg.dep_min_shared, metric=cfg.dep_metric)
    return (A, parts) if want_parts else A
