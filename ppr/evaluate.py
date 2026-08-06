r"""Score the reconstructed blueprint against the one the project already has.

The task is recreating a blueprint's formalisation edges from the other signals
in the graph: for each statement, which Lean declarations formalise it. The
`\lean{}` annotations (or the graph's FORMALIZES edges) are the answer key --
read here, never read by :mod:`ppr.search`.

## What is being compared

Both blueprints are bipartite graphs on the *same, identified* node sets --
statements on one side, declarations on the other, every node carrying a uid
that appears in both. So a prediction is an edge set, and the four numbers are:

    precision   TP / |E_pred|          how much of what we drew is real
    recall      TP / |E_true|          how much of the real blueprint we drew
    F2          5PR / (4P + R)         recall weighted four to one
    GED         |E_pred \ E_true| + |E_true \ E_pred|

**On the graph edit distance.** Node correspondence is *given* by the uids
rather than searched for, so the general (NP-hard) graph edit distance collapses
to exactly the symmetric difference of the two edge sets: no node insertions or
deletions are needed -- the node sets are equal -- and no relabelling is free to
choose. Every edit is one edge insertion or one edge deletion, so `GED = FP + FN`
and the optimal edit script is that set of edges. It is reported raw, per
statement, and as a fraction of `|E_true|`, where 1.0 is what predicting nothing
would cost.

All four are micro-averaged: an edge is an edge, whichever statement it hangs
off. Statements with no answer key are excluded entirely -- their true edge set
is unknown, not empty, so counting our predictions there as false positives
would charge us for being right about an unannotated statement.

## Cutoffs

A ranking becomes an edge set by taking its top `c`. The whole curve is
reported, because the choice is a real trade-off and F2 picks a different point
than GED does: `c = 1` is one edge per statement (mean truth is about one), and
`c = 20` is the k the retriever runs at.

    python -m ppr.evaluate                     # dev pair, default config
    python -m ppr.evaluate --projects carleson # the held-out set. once.
    python -m ppr.evaluate --truth formalizes  # answer key from the graph edges
"""

import argparse

import numpy as np

from . import order as order_mod
from .graph import summarize
from .prior import apply as apply_prior
from .features import FEATURES
from .search import (Config, build_graph, confidence_gate, expand,
                     search_all, sweep_alpha)

#: Iterate here. carleson is held out; the rest are neither.
DEV = ("ergodic-theory", "brownian-motion")
HELD_OUT = "carleson"

CUTOFFS = (1, 2, 5, 10, 20)
SYSTEMS = ("cosine", "+ppr")


def formalizes_truth(project, nl_uid, decl_uid, driver=None):
    r"""Answer key from the graph's FORMALIZES edges instead of `\lean{}` text.

    Matched on uid in both directions, so it does not depend on which way the
    importer wrote the edge. Returns one column-index array per matrix row.
    """
    own = driver is None
    driver = driver or order_mod.connect()
    try:
        with driver.session(database=project) as session:
            pairs = [(r["a"], r["b"]) for r in session.run(
                "MATCH (a)-[:FORMALIZES]-(b) RETURN a.uid AS a, b.uid AS b")]
    finally:
        if own:
            driver.close()

    col = {}
    for i, u in enumerate(decl_uid):
        col.setdefault(str(u), []).append(i)
    row = {str(u): i for i, u in enumerate(nl_uid)}

    out = [set() for _ in range(len(nl_uid))]
    for a, b in pairs:
        for x, y in ((a, b), (b, a)):
            if str(x) in row and str(y) in col:
                out[row[str(x)]].update(col[str(y)])
    return [np.array(sorted(s), dtype=np.int64) for s in out]


def edge_metrics(rankings, truth, rows, cutoff):
    """precision / recall / F2 / GED for the top-`cutoff` edge set.

    Micro-averaged over edges. `GED` is the symmetric difference; see the module
    docstring for why that is the exact edit distance here.
    """
    tp = pred = gold = 0
    for i in rows:
        want = set(int(x) for x in truth[i])
        got = set(int(c) for c in list(rankings[i])[:cutoff])
        tp += len(want & got)
        pred += len(got)
        gold += len(want)
    precision = tp / pred if pred else 0.0
    recall = tp / gold if gold else 0.0
    f2 = (5 * precision * recall / (4 * precision + recall)
          if (precision + recall) > 0 else 0.0)
    ged = (pred - tp) + (gold - tp)            # false positives + false negatives
    return {"precision": precision, "recall": recall, "f2": f2,
            "ged": ged, "ged_per_stmt": ged / max(len(rows), 1),
            "ged_norm": ged / max(gold, 1),
            "tp": tp, "pred": pred, "gold": gold, "n": len(rows)}


def run_project(project, cfg, truth_source="lean", driver=None, verbose=True):
    """Evaluate one project. Returns a dict keyed by system then cutoff."""
    data = np.load(order_mod.matrix_path(project), allow_pickle=True)
    cos = apply_prior(data["cos"], data["nl_kind"], data["lean_kind"],
                      weight=cfg.kind_weight)
    order = order_mod.load_order(project, driver=driver)

    if truth_source == "lean":
        truth = list(data["truth"])
    elif truth_source == "formalizes":
        truth = formalizes_truth(project, data["nl_uid"], order["uid"], driver=driver)
    else:
        raise ValueError(f"truth must be lean or formalizes, not {truth_source!r}")

    rows = [i for i in range(cos.shape[0]) if len(truth[i])]
    if not rows:
        if verbose:
            print(f"  {project}: no statement has an answer under "
                  f"truth={truth_source}; skipped")
        return None

    A = build_graph(order, cfg, project=project, verbose=verbose)
    shape = summarize(A, order["module"])
    if verbose:
        gold = sum(len(truth[i]) for i in rows)
        print(f"  {project}: {cos.shape[0]} statements x {cos.shape[1]} declarations; "
              f"{len(rows)} annotated, {gold} true edges")
        print(f"    graph: {shape['edges']} edges over {shape['nodes']} nodes, "
              f"{shape['isolated']} isolated, {shape['modules']} modules")

    result = search_all(cos, A, cfg)
    ranks = {"cosine": result.baseline, "+ppr": result.ranking}
    return {"project": project, "shape": shape, "stats": result.stats,
            "rows": rows, "truth": truth,
            "metrics": {s: {c: edge_metrics(ranks[s], truth, rows, c)
                            for c in CUTOFFS} for s in SYSTEMS}}


ALPHAS = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)


def expansion_report(project, cfg, extras=(0, 5, 10, 20, 40), fractions=(1.0, 0.5, 0.25),
                     truth_source="lean", driver=None, verbose=True):
    """Recall against candidate budget, PPR expansion vs the cosine at equal cost.

    The comparison every row makes: `budget` candidates chosen as anchors plus
    PPR expansion, against the cosine's own top-`budget`. Anything else would be
    the free lunch of simply looking at more declarations.
    """
    data = np.load(order_mod.matrix_path(project), allow_pickle=True)
    cos = apply_prior(data["cos"], data["nl_kind"], data["lean_kind"],
                      weight=cfg.kind_weight)
    order = order_mod.load_order(project, driver=driver)
    if truth_source == "lean":
        truth = list(data["truth"])
    else:
        truth = formalizes_truth(project, data["nl_uid"], order["uid"], driver=driver)
    rows = [i for i in range(cos.shape[0]) if len(truth[i])]
    if not rows:
        return None

    A = build_graph(order, cfg, project=project, verbose=verbose)
    by_cos = np.argsort(-cos, axis=1, kind="stable")
    gold = sum(len(truth[i]) for i in rows)

    runs = []
    for fraction in fractions:
        gate = None if fraction >= 1.0 else confidence_gate(cos, fraction)
        for extra in extras:
            if extra == 0 and fraction != fractions[0]:
                continue                      # the no-expansion row is the same
            cand, stats = expand(cos, A, cfg, extra=extra, gate=gate)
            hit = budget = base = 0
            for i in rows:
                want = set(int(x) for x in truth[i])
                got = set(int(c) for c in cand[i])
                hit += len(want & got)
                budget += len(got)
                base += len(want & set(int(c) for c in by_cos[i][:len(got)]))
            runs.append({"fraction": fraction, "extra": extra,
                         "budget": budget / len(rows),
                         "ppr": hit / gold, "cosine": base / gold})
    return {"project": project, "rows": len(rows), "gold": gold, "runs": runs}


def expansion_table(result):
    lines = [f"\n{result['project']}  recall vs candidate budget  "
             f"({result['rows']} statements, {result['gold']} true edges)",
             f"  {'strategy':30}{'budget':>9}{'PPR':>9}{'cosine':>9}{'delta':>9}"]
    for r in result["runs"]:
        who = ("all queries" if r["fraction"] >= 1.0
               else f"least-confident {int(r['fraction'] * 100)}%")
        label = "anchors only" if r["extra"] == 0 else f"+{r['extra']} to {who}"
        lines.append(f"  {label:30}{r['budget']:>9.1f}{r['ppr']:>9.3f}"
                     f"{r['cosine']:>9.3f}{r['ppr'] - r['cosine']:>+9.3f}")
    return "\n".join(lines)


def sweep_project(project, cfg, alphas=ALPHAS, truth_source="lean", driver=None,
                  cutoff=1, verbose=True):
    """Each feature alone, and all together, across fusion weights.

    Features are built once and each walk runs once; only the fusion is redone
    per alpha. `alpha = 0` is the cosine order on the union, so it is the
    like-for-like floor for every row.
    """
    import scipy.sparse as sp

    data = np.load(order_mod.matrix_path(project), allow_pickle=True)
    cos = apply_prior(data["cos"], data["nl_kind"], data["lean_kind"],
                      weight=cfg.kind_weight)
    order = order_mod.load_order(project, driver=driver)
    if truth_source == "lean":
        truth = list(data["truth"])
    else:
        truth = formalizes_truth(project, data["nl_uid"], order["uid"], driver=driver)
    rows = [i for i in range(cos.shape[0]) if len(truth[i])]
    if not rows:
        return None

    all_on = Config(**{**cfg.__dict__, "features": {f: 1.0 for f in FEATURES}})
    _, parts = build_graph(order, all_on, project=project, verbose=verbose,
                           want_parts=True)
    shape = next(iter(parts.values())).shape
    graphs = list(parts.items()) + [("ALL", sum(parts.values(), sp.csr_matrix(shape)))]

    base = edge_metrics(np.argsort(-cos, axis=1, kind="stable"), truth, rows, cutoff)
    table = {}
    for label, A in graphs:
        ranked = sweep_alpha(cos, A.tocsr(), cfg, alphas=alphas)
        table[label] = {a: edge_metrics(r, truth, rows, cutoff)
                        for a, r in ranked.items()}
    return {"project": project, "cutoff": cutoff, "rows": len(rows),
            "cosine": base, "table": table, "alphas": alphas}


def sweep_table(result, metric="ged"):
    """features x alpha, as a delta against the plain cosine (positive = better)."""
    alphas = result["alphas"]
    base = result["cosine"][metric]
    better = (lambda d: -d) if metric == "ged" else (lambda d: d)
    lines = [f"\n{result['project']}  {metric.upper()} vs alpha at cutoff "
             f"{result['cutoff']}  ({result['rows']} statements, "
             f"cosine {metric.upper()} = {base:g})",
             "  positive = better than the cosine",
             f"  {'feature':13}" + "".join(f"{a:>8g}" for a in alphas)]
    for label, row in result["table"].items():
        cells = "".join(f"{better(row[a][metric] - base):>8.0f}"
                        if metric == "ged" else
                        f"{row[a][metric] - base:>8.4f}" for a in alphas)
        lines.append(f"  {label:13}" + cells)
    return "\n".join(lines)


def ablate_project(project, cfg, truth_source="lean", driver=None, cutoff=1,
                   verbose=True):
    """Score each edge feature alone, and all of them together, on one project.

    The features are built once and reused, so this costs one graph build rather
    than seven. Returns a list of `(label, metrics_at_cutoff)`, cosine first.
    """
    import scipy.sparse as sp

    data = np.load(order_mod.matrix_path(project), allow_pickle=True)
    cos = apply_prior(data["cos"], data["nl_kind"], data["lean_kind"],
                      weight=cfg.kind_weight)
    order = order_mod.load_order(project, driver=driver)
    if truth_source == "lean":
        truth = list(data["truth"])
    else:
        truth = formalizes_truth(project, data["nl_uid"], order["uid"], driver=driver)
    rows = [i for i in range(cos.shape[0]) if len(truth[i])]
    if not rows:
        return None

    all_on = Config(**{**cfg.__dict__, "features": {f: 1.0 for f in FEATURES}})
    _, parts = build_graph(order, all_on, project=project, verbose=verbose,
                           want_parts=True)

    out = [("cosine", edge_metrics(np.argsort(-cos, axis=1, kind="stable"),
                                   truth, rows, cutoff))]
    for label, A in list(parts.items()) + [
            ("ALL", sum(parts.values(), sp.csr_matrix(next(iter(parts.values())).shape)))]:
        res = search_all(cos, A.tocsr(), cfg)
        out.append((label, edge_metrics(res.ranking, truth, rows, cutoff)))
    return {"project": project, "cutoff": cutoff, "rows": len(rows), "runs": out}


def ablation_table(result):
    """One project's feature ablation, sorted by nothing -- build order is the story."""
    lines = [f"\n{result['project']}  feature ablation at cutoff "
             f"{result['cutoff']}  ({result['rows']} annotated statements)",
             f"  {'feature':14}{'precision':>11}{'recall':>9}{'F2':>9}{'GED':>8}"]
    base = dict(result["runs"])["cosine"]
    for label, m in result["runs"]:
        delta = base["ged"] - m["ged"]
        mark = "" if label == "cosine" else f"   {delta:+d} vs cosine"
        lines.append(f"  {label:14}{m['precision']:>11.4f}{m['recall']:>9.4f}"
                     f"{m['f2']:>9.4f}{m['ged']:>8d}{mark}")
    return "\n".join(lines)


def block(r):
    """One project's table: systems x cutoffs."""
    s = r["stats"]
    m = r["metrics"]
    gold = m["cosine"][1]["gold"]
    out = [f"\n{r['project']}  ({m['cosine'][1]['n']} annotated statements, "
           f"{gold} true edges, {s['declarations']} declarations, "
           f"{s['seconds_per_query'] * 1000:.1f} ms/query)"]
    out.append(f"  {'':8}" + "".join(f"{'@' + str(c):>10}" for c in CUTOFFS))
    for name in SYSTEMS:
        for metric, fmt in (("precision", "{:>10.4f}"), ("recall", "{:>10.4f}"),
                            ("f2", "{:>10.4f}"), ("ged", "{:>10d}"),
                            ("ged_norm", "{:>10.3f}")):
            label = f"{name} {metric}"
            out.append(f"  {label:<16}"
                       + "".join(fmt.format(m[name][c][metric]) for c in CUTOFFS))
        out.append("")
    return "\n".join(out)


def pooled(results):
    """Edge-weighted totals across projects -- one vote per edge, not per project."""
    out = {}
    for name in SYSTEMS:
        out[name] = {}
        for c in CUTOFFS:
            tp = sum(r["metrics"][name][c]["tp"] for r in results)
            pred = sum(r["metrics"][name][c]["pred"] for r in results)
            gold = sum(r["metrics"][name][c]["gold"] for r in results)
            n = sum(r["metrics"][name][c]["n"] for r in results)
            p = tp / pred if pred else 0.0
            rec = tp / gold if gold else 0.0
            f2 = 5 * p * rec / (4 * p + rec) if (p + rec) > 0 else 0.0
            ged = (pred - tp) + (gold - tp)
            out[name][c] = {"precision": p, "recall": rec, "f2": f2, "ged": ged,
                            "ged_per_stmt": ged / max(n, 1),
                            "ged_norm": ged / max(gold, 1),
                            "tp": tp, "pred": pred, "gold": gold, "n": n}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--projects", nargs="*", default=list(DEV),
                   help=f"default: the dev pair {DEV}")
    p.add_argument("--truth", default="lean", choices=("lean", "formalizes"))
    p.add_argument("--top-k", type=int, default=Config.top_k)
    p.add_argument("--top-n", type=int, default=Config.top_n)
    p.add_argument("--anchors", default=Config.anchor_source,
                   choices=("cosine", "hungarian"),
                   help="where the top-k anchors come from")
    p.add_argument("--hungarian-mode", default=Config.hungarian_mode,
                   choices=("perrow", "global"))
    p.add_argument("--kind-weight", type=float, default=Config.kind_weight,
                   help="weight of the kind-agreement prior; 0 disables it")
    p.add_argument("--base-score", default=Config.base_score,
                   choices=("auto", "cosine", "anchor_rank"),
                   help="what plays S_rerank in step (f)")
    p.add_argument("--seed", default=Config.seed, choices=("rr", "uniform", "prop", "softmax"))
    p.add_argument("--restart", type=float, default=Config.restart)
    p.add_argument("--alpha", type=float, default=Config.alpha)
    p.add_argument("--fusion", default=Config.fusion, choices=("rank", "mass"))
    p.add_argument("--direction", default=Config.direction,
                   choices=("both", "succ", "pred"))
    p.add_argument("--gap-decay", type=float, default=Config.gap_decay)
    p.add_argument("--max-gap", type=int, default=Config.max_gap)
    p.add_argument("--feature", nargs="*", default=None, metavar="NAME=W",
                   help="edge feature weights, e.g. --feature overlap=1 embedding=2; "
                        "default is every feature at 1.0")
    p.add_argument("--feature-top-m", type=int, default=Config.feature_top_m)
    p.add_argument("--ablate", action="store_true",
                   help="also run each feature alone, and the union, on the same rows")
    p.add_argument("--expand", action="store_true",
                   help="recall vs candidate budget: PPR expansion against the "
                        "cosine at equal cost. This is what PPR is good at.")
    p.add_argument("--extra", nargs="*", type=int, default=None,
                   help="expansion sizes for --expand (default 0 5 10 20 40)")
    p.add_argument("--sweep", action="store_true",
                   help="each feature alone across a range of fusion weights")
    p.add_argument("--cutoff", type=int, default=1,
                   help="edge-set size for --ablate / --sweep (default 1)")
    p.add_argument("--dep-field", default=Config.dep_field,
                   choices=("combined", "dependency_refs", "proof_dependency_refs"))
    p.add_argument("--dep-min-shared", type=int, default=Config.dep_min_shared)
    p.add_argument("--dep-metric", default=Config.dep_metric,
                   choices=("count", "idf", "jaccard"))
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()

    cfg = Config(top_k=a.top_k, top_n=a.top_n, seed=a.seed, restart=a.restart,
                 anchor_source=a.anchors, hungarian_mode=a.hungarian_mode,
                 base_score=a.base_score, kind_weight=a.kind_weight,
                 alpha=a.alpha, fusion=a.fusion, direction=a.direction,
                 gap_decay=a.gap_decay, max_gap=a.max_gap,
                 dep_field=a.dep_field, dep_min_shared=a.dep_min_shared,
                 dep_metric=a.dep_metric, feature_top_m=a.feature_top_m)
    if a.feature is not None:
        weights = {f: 0.0 for f in FEATURES}
        for item in a.feature:
            name, _, w = item.partition("=")
            if name not in FEATURES:
                p.error(f"unknown feature {name!r}; choose from {', '.join(FEATURES)}")
            weights[name] = float(w) if w else 1.0
        cfg.features = weights

    if HELD_OUT in a.projects:
        print(f"note: {HELD_OUT} is held out -- a final check, not a step in a loop.\n")
    print(f"config: {cfg.describe()}   truth={a.truth}\n")

    driver = order_mod.connect()
    results = []
    try:
        if a.expand:
            for project in a.projects:
                res = expansion_report(
                    project, cfg, truth_source=a.truth, driver=driver,
                    verbose=not a.quiet,
                    **({"extras": tuple(a.extra)} if a.extra else {}))
                if res:
                    print(expansion_table(res))
            return 0
        if a.sweep:
            for project in a.projects:
                res = sweep_project(project, cfg, truth_source=a.truth,
                                    driver=driver, cutoff=a.cutoff,
                                    verbose=not a.quiet)
                if res:
                    print(sweep_table(res, "ged"))
                    print(sweep_table(res, "f2"))
            return 0
        if a.ablate:
            for project in a.projects:
                abl = ablate_project(project, cfg, truth_source=a.truth,
                                     driver=driver, cutoff=a.cutoff,
                                     verbose=not a.quiet)
                if abl:
                    print(ablation_table(abl))
            return 0
        for project in a.projects:
            r = run_project(project, cfg, truth_source=a.truth, driver=driver,
                            verbose=not a.quiet)
            if r:
                results.append(r)
    finally:
        driver.close()

    for r in results:
        print(block(r))

    if len(results) > 1:
        agg = pooled(results)
        gold = agg["cosine"][1]["gold"]
        print(f"\npooled over {len(results)} projects "
              f"({agg['cosine'][1]['n']} statements, {gold} true edges)")
        print(f"  {'':8}" + "".join(f"{'@' + str(c):>10}" for c in CUTOFFS))
        for name in SYSTEMS:
            for metric, fmt in (("precision", "{:>10.4f}"), ("recall", "{:>10.4f}"),
                                ("f2", "{:>10.4f}"), ("ged", "{:>10d}"),
                                ("ged_norm", "{:>10.3f}")):
                label = f"{name} {metric}"
                print(f"  {label:<16}"
                      + "".join(fmt.format(agg[name][c][metric]) for c in CUTOFFS))
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
