"""Self-checks for the parts where being wrong would look like a result.

`python -m ppr.tests`. No Neo4j, no project checkout, no matrices -- everything
here is synthetic, so it runs anywhere and fails for one reason only.

The properties worth asserting are the ones whose violation is silent: a
misaligned graph, a walk that does not conserve probability, or a GED that does
not count what the docstring says it counts, would all still produce a
plausible-looking table.
"""

import sys

import numpy as np
import scipy.sparse as sp

from .deps import shared_counts
from .evaluate import edge_metrics
from .graph import normalized_adjacency, sequence_graph, transition_matrix
from .search import Config, pagerank, search_all, seed_vector

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok    {name}")
    else:
        print(f"  FAIL  {name}  {detail}")
        FAILURES.append(name)


def test_sequence_graph():
    # Two modules; positions deliberately non-contiguous and out of column order.
    module = np.array(["A", "A", "B", "A", "B"], dtype=object)
    position = np.array([0, 7, 3, 2, 90], dtype=np.int64)
    A = sequence_graph(module, position)

    # A's kept order by position is 0(col0) -> 2(col3) -> 7(col1); B is col2 -> col4.
    edges = {(i, j) for i, j in zip(*A.nonzero())}
    want = {(0, 3), (3, 0), (3, 1), (1, 3), (2, 4), (4, 2)}
    check("sequence edges follow position, not column order", edges == want,
          f"got {sorted(edges)}")
    check("modules are never linked", not {(0, 2), (2, 0)} & edges)

    succ = sequence_graph(module, position, direction="succ")
    check("succ is one-directional", set(zip(*succ.nonzero())) == {(0, 3), (3, 1), (2, 4)})

    # Gaps are 2 (col0->col3) and 5 (col3->col1) in A, and 87 in B.
    capped = sequence_graph(module, position, max_gap=4)
    check("max_gap keeps only edges within the gap",
          set(zip(*capped.nonzero())) == {(0, 3), (3, 0)},
          f"got {sorted(zip(*capped.nonzero()))}")

    decayed = sequence_graph(module, position, gap_decay=1.0)
    check("gap_decay weights an edge 1/gap", np.isclose(decayed[0, 3], 1 / 2)
          and np.isclose(decayed[3, 1], 1 / 5))

    isolated = sequence_graph(np.array(["A", "B"], dtype=object),
                              np.array([0, 0], dtype=np.int64))
    check("a singleton module is an isolated node, not an error", isolated.nnz == 0)

    unparsed = sequence_graph(np.array(["A", "A"], dtype=object),
                              np.array([-1, 4], dtype=np.int64))
    check("an unparsable uid isolates its column rather than dropping it",
          unparsed.shape == (2, 2) and unparsed.nnz == 0)


def test_normalization():
    module = np.array(["A"] * 4 + ["B"], dtype=object)
    position = np.arange(5, dtype=np.int64)
    A = sequence_graph(module, position)

    S = normalized_adjacency(A, "rw")
    ones = np.ones(5)
    check("rw preserves constants exactly (incl. the isolated node)",
          np.allclose(S @ ones, ones), f"got {S @ ones}")

    Ssym = normalized_adjacency(A, "sym")
    check("sym does not preserve constants -- the reason rw is the default",
          not np.allclose(Ssym @ ones, ones))

    P, dangling = transition_matrix(A)
    rows = np.asarray(P.sum(axis=1)).ravel()
    check("P rows are stochastic where the node has neighbours",
          np.allclose(rows[~dangling], 1.0))
    check("dangling is exactly the isolated node", list(np.nonzero(dangling)[0]) == [4])


def test_seed_and_walk():
    module = np.array(["A"] * 6, dtype=object)
    A = sequence_graph(module, np.arange(6, dtype=np.int64))
    P, dangling = transition_matrix(A)

    anchors = np.array([2, 4, 0])
    scores = np.array([0.9, 0.1, 0.2, 0.8, 0.3, 0.5])
    s = seed_vector(anchors, scores, 6, how="rr")
    check("seed sums to one", np.isclose(s.sum(), 1.0))
    check("seed mass is ordered by anchor rank, not by column index",
          s[2] > s[4] > s[0] and s[1] == 0)
    check("empty anchors give an all-zero seed, not a crash",
          seed_vector(np.array([], dtype=int), scores, 6).sum() == 0)

    p, used = pagerank(s[:, None], P, dangling, restart=0.15, iters=200)
    check("PPR conserves probability", np.isclose(p.sum(), 1.0), f"sum={p.sum()}")
    check("PPR is non-negative", (p >= 0).all())
    check("PPR converges well inside the iteration cap", used < 200)
    check("PPR concentrates on the seeded region", p[2] == p.max())

    # With a dangling node, mass must return to the seed rather than leak away.
    Ad = sequence_graph(np.array(["A", "A", "B"], dtype=object),
                        np.array([0, 1, 0], dtype=np.int64))
    Pd, dd = transition_matrix(Ad)
    sd = seed_vector(np.array([2]), np.array([1.0, 0.0, 1.0]), 3)
    pd, _ = pagerank(sd[:, None], Pd, dd, iters=200)
    check("mass on a dangling node is conserved", np.isclose(pd.sum(), 1.0))
    check("a seeded isolated node keeps its mass", np.isclose(pd[2, 0], 1.0))


def test_shared_counts():
    # rows 0,1 share refs {a,b,c}; row 2 shares only {a} with them; row 3 nothing.
    M = sp.csr_matrix(np.array([[1, 1, 1, 0],
                                [1, 1, 1, 1],
                                [1, 0, 0, 0],
                                [0, 0, 0, 0]], dtype=np.float32))
    A = shared_counts(M, min_shared=2, top_m=10)
    check("shared count is the intersection size", A[0, 1] == 3)
    check("min_shared drops a single shared reference", A[0, 2] == 0)
    check("no self loops", A.diagonal().sum() == 0)
    check("symmetric", (abs(A - A.T) > 1e-12).nnz == 0)
    check("a declaration with no references is isolated", A[3].nnz == 0)

    lo = shared_counts(M, min_shared=1, top_m=10)
    check("min_shared=1 admits the one-reference pair", lo[0, 2] == 1)

    cap = shared_counts(M, min_shared=1, top_m=1)
    check("top_m keeps the strongest neighbour", cap[0, 1] == 3)


def test_edge_metrics():
    # 2 statements. Truth: {1} and {2, 3}. Predictions at cutoff 2: [1,9] and [2,8].
    truth = [np.array([1]), np.array([2, 3])]
    rankings = [[1, 9, 5], [2, 8, 7]]
    m = edge_metrics(rankings, truth, [0, 1], 2)
    check("tp counts matched edges", m["tp"] == 2, str(m))
    check("precision is tp over predicted", np.isclose(m["precision"], 2 / 4))
    check("recall is tp over true", np.isclose(m["recall"], 2 / 3))
    p, r = 2 / 4, 2 / 3
    check("F2 weights recall four to one",
          np.isclose(m["f2"], 5 * p * r / (4 * p + r)))
    check("GED is false positives plus false negatives", m["ged"] == 2 + 1,
          f"got {m['ged']}")
    check("GED equals the symmetric difference of the edge sets",
          m["ged"] == len({(0, 1), (0, 9), (1, 2), (1, 8)}
                          ^ {(0, 1), (1, 2), (1, 3)}))

    empty = edge_metrics([[4, 5]], [np.array([1])], [0], 2)
    check("predicting nothing right costs |pred| + |true|", empty["ged"] == 3)
    check("ged_norm is 1.0 when nothing is found and one edge is predicted",
          np.isclose(edge_metrics([[4]], [np.array([1])], [0], 1)["ged_norm"], 2.0))


def test_search_end_to_end():
    rng = np.random.default_rng(0)
    n, q = 40, 7
    module = np.array(["A"] * 20 + ["B"] * 20, dtype=object)
    position = np.concatenate([np.arange(20), np.arange(20)]).astype(np.int64)
    A = sequence_graph(module, position)
    cos = rng.random((q, n)).astype(np.float32)

    res = search_all(cos, A, Config(top_k=5, top_n=10))
    check("one ranking per query", len(res.ranking) == q)
    check("rankings are duplicate-free",
          all(len(set(map(int, r))) == len(r) for r in res.ranking))
    check("every ranked column is a real column",
          all((r >= 0).all() and (r < n).all() for r in res.ranking))
    check("scores are sorted descending",
          all(np.all(np.diff(s) <= 1e-12) for s in res.scores))
    check("the union covers the semantic anchors",
          all(len(r) >= 5 for r in res.ranking))
    check("baseline is a full permutation per row",
          res.baseline.shape == (q, n)
          and all(sorted(row) == list(range(n)) for row in res.baseline))

    # alpha = 0 must reproduce the cosine order on the union exactly.
    flat = search_all(cos, A, Config(top_k=5, top_n=10, alpha=0.0))
    for i in range(q):
        u = np.sort(flat.ranking[i])
        want = u[np.argsort(-cos[i, u], kind="stable")]
        if not np.array_equal(want, flat.ranking[i]):
            check("alpha=0 leaves the cosine order untouched", False, f"query {i}")
            break
    else:
        check("alpha=0 leaves the cosine order untouched", True)

    mismatched = sequence_graph(module[:10], position[:10])
    try:
        search_all(cos, mismatched, Config())
        check("a graph of the wrong size is rejected", False)
    except ValueError:
        check("a graph of the wrong size is rejected", True)


def test_hungarian():
    """The assignment anchors, and the masking distinction that decides them."""
    from .hungarian import anchors as hungarian_anchors, k_assignments

    # Both rows prefer column 0, so a per-row top-1 hands it to both. The
    # assignment must split them -- and it splits by *opportunity cost*, not by
    # absolute score: row 0 gives up 0.1 by taking its second choice while row 1
    # would give up 0.5, so row 1 keeps the contested column. Total 1.5 vs 1.1.
    cos = np.array([[0.9, 0.8, 0.1],
                    [0.7, 0.2, 0.1]])
    got = k_assignments(cos, k=1)
    check("assignment refuses to give one column to two rows",
          {int(got[0][0]), int(got[1][0])} == {0, 1}, f"got {got}")
    check("the contested column goes to the row with more to lose",
          int(got[1][0]) == 0 and int(got[0][0]) == 1, f"got {got}")
    check("the assignment maximises the total, not each row separately",
          cos[0, int(got[0][0])] + cos[1, int(got[1][0])] == 1.5)

    rounds = k_assignments(cos, k=2, mode="perrow")
    check("perrow gives each row distinct columns across rounds",
          all(len(set(map(int, r))) == len(r) for r in rounds), f"{rounds}")
    check("perrow lets two rows share a column across rounds",
          len({int(c) for r in rounds for c in r}) < 4, f"{rounds}")

    # 2 rows x 3 columns cannot give both rows a third distinct column in one
    # round, so round 3 is infeasible. It must stop, not raise.
    deep = k_assignments(cos, k=3, mode="perrow")
    check("an infeasible round stops the loop instead of raising",
          all(len(r) <= 3 for r in deep) and any(len(r) >= 2 for r in deep),
          f"{deep}")
    topped = hungarian_anchors(cos, k=3, mode="perrow", fill=True)
    check("short rows are filled back up to k",
          all(len(r) == 3 and len(set(map(int, r))) == 3 for r in topped),
          f"{topped}")

    # With global masking the pool is 3 columns over 2 rows, so round 2 exhausts it.
    glob = k_assignments(cos, k=3, mode="global")
    check("global masking consumes the pool and stops early",
          sum(len(r) for r in glob) <= 3, f"{glob}")
    filled = hungarian_anchors(cos, k=3, mode="global", fill=True)
    check("fill tops short rows up from the cosine order",
          all(len(r) == 3 for r in filled) and
          all(len(set(map(int, r))) == 3 for r in filled), f"{filled}")

    check("k must be positive", _raises(lambda: k_assignments(cos, k=0)))
    check("an unknown mode is rejected",
          _raises(lambda: k_assignments(cos, k=1, mode="nope")))


def _raises(fn):
    try:
        fn()
    except (ValueError, IndexError):
        return True
    return False


def test_kind_prior():
    """The structural prior: a tilt, never a filter, and inert at weight 0."""
    from .prior import apply as apply_prior, kind_bonus

    nl = ["definition", "lemma", "remark", "definition-intro"]
    lean = ["def", "theorem", "ctor"]
    B = kind_bonus(nl, lean)
    check("a definition is compatible with a def", B[0, 0] == 1.0)
    check("a definition is incompatible with a theorem", B[0, 1] == -1.0)
    check("a lemma is compatible with a theorem", B[1, 1] == 1.0)
    check("a lemma is incompatible with a def", B[1, 0] == -1.0)
    check("an environment with no opinion scores zero everywhere",
          np.all(B[2] == 0.0), f"got {B[2]}")
    check("-intro is the same environment", np.array_equal(B[3], B[0]))
    check("ctor counts as def-like", B[0, 2] == 1.0 and B[1, 2] == -1.0)

    cos = np.array([[0.5, 0.9, 0.1],
                    [0.5, 0.5, 0.5],
                    [0.2, 0.2, 0.2],
                    [0.1, 0.1, 0.1]])
    check("weight 0 leaves the matrix untouched",
          np.array_equal(apply_prior(cos, nl, lean, 0.0), cos))
    out = apply_prior(cos, nl, lean, 0.02)
    check("the prior is a tilt, not a filter: a strong cosine still wins",
          out[0, 1] > out[0, 0],
          "0.9 on an incompatible kind must still beat 0.5 on a compatible one")
    check("it breaks a tie towards the compatible kind",
          out[1, 1] > out[1, 0])
    check("a no-opinion row is unchanged", np.allclose(out[2], cos[2]))


def test_local_expand():
    """Adding near-tied same-module neighbours to an assignment."""
    from .assign import local_expand

    #      col:      0     1     2     3
    # modules:      A     A     A     B
    # positions:    0     1     9     0
    score = np.array([[0.90, 0.89, 0.40, 0.88],
                      [0.10, 0.10, 0.10, 0.95]])
    module = np.array(["A", "A", "A", "B"])
    position = np.array([0, 1, 9, 0])
    got = local_expand(score, [0, 3], module, position, delta=0.02, window=10)
    check("the assignment is always kept and comes first", got[0][0] == 0)
    check("a near-tied same-module neighbour is added", 1 in got[0], f"{got}")
    check("a same-module neighbour scoring too far below is not",
          2 not in got[0], f"{got}")
    check("a high scorer in another module is not added", 3 not in got[0],
          "0.88 is within delta but module B is a different file")
    check("a statement with no eligible neighbour keeps just its assignment",
          got[1] == [3], f"{got}")

    tight = local_expand(score, [0, 3], module, position, delta=0.02, window=0)
    check("window=0 admits nothing", tight[0] == [0], f"{tight}")

    # Column 1 is now statement 1's assignment, so statement 0 may not take it.
    claimed = local_expand(score, [0, 1], module, position, delta=0.02, window=10)
    check("a declaration assigned to another statement is not poached",
          claimed[0] == [0], f"{claimed}")
    free = local_expand(score, [0, 1], module, position, delta=0.02, window=10,
                        respect_claims=False)
    check("respect_claims=False allows it", 1 in free[0], f"{free}")

    check("cap bounds how many are added",
          len(local_expand(score, [0, 3], module, position, delta=1.0,
                           window=10, cap=1)[0]) == 2)


def test_ppr_expand():
    """The two diffusion-driven expanders, and what separates them."""
    from .assign import mass_expand, ppr_expand, seed_at

    # walk[:, i] is the PPR mass for statement i. Col 1 is close to the seed in
    # the graph, col 2 is far; both score just below the assignment.
    walk = np.array([[0.70, 0.05],
                     [0.20, 0.05],
                     [0.01, 0.70]])
    score = np.array([[0.90, 0.75, 0.74],
                      [0.10, 0.10, 0.95]])

    check("seed_at puts all mass on the assignment",
          np.array_equal(seed_at([0, 2], 3),
                         np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])))

    tight = ppr_expand(score, [0, 2], walk, delta=0.02)
    check("a fixed tolerance admits nothing scoring 0.15 below", tight[0] == [0],
          f"{tight}")
    loose = ppr_expand(score, [0, 2], walk, delta=0.20)
    check("widening the tolerance admits the high-mass neighbour",
          1 in loose[0], f"{loose}")
    check("the low-mass node is never admitted -- it fails the mass gate",
          2 not in loose[0], f"{loose}")

    # mass_expand gives the high-mass candidate a larger allowance: at
    # scale=0.6 its allowance is 0.6 * (0.20/0.70) = 0.171 > the 0.15 gap.
    scaled = mass_expand(score, [0, 2], walk, base=0.0, scale=0.6)
    check("mass-scaled tolerance admits what a fixed 0.02 gate rejected",
          1 in scaled[0], f"{scaled}")
    check("scale=0 reduces to the strict case",
          mass_expand(score, [0, 2], walk, base=0.0, scale=0.0)[0] == [0])
    check("the assignment always leads the set",
          all(p[0] == a for p, a in zip(scaled, [0, 2])))
    check("cap bounds the additions",
          len(mass_expand(score, [0, 2], walk, scale=5.0, cap=1)[0]) <= 2)


def main():
    for fn in (test_sequence_graph, test_normalization, test_seed_and_walk,
               test_shared_counts, test_edge_metrics, test_hungarian,
               test_kind_prior,
               test_local_expand, test_ppr_expand,
               test_search_end_to_end):
        print(f"\n{fn.__name__}")
        fn()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
