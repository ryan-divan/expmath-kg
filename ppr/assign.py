r"""Turning one assignment into the set of declarations a statement needs.

11.5% of statements have more than one declaration, but those carry 15.6% of all
true edges, so predicting one declaration per statement caps recall at 0.844.
Each function here starts from an assignment (one declaration per statement) and
adds to it; they differ only in how they choose what to add.

    local_expand   same module, within a source-order window   F2 0.7400
    ppr_expand     PPR mass around the assignment              F2 0.7405
    mass_expand    PPR mass, with a mass-scaled tolerance      F2 0.7299

All three threshold the score **relative to that statement's own top score**,
which is what makes them transfer across projects -- an absolute threshold does
not, because cosine scales and formalisation densities differ per project.

Pooled F2 hides the thing that matters, so read them per truth-set size:

    bucket      assignment  local_expand  ppr_expand  mass_expand
    size 1          0.8196        0.8308      0.8198       0.7956
    size 2          0.4658        0.5920      0.6092       0.6491
    size >=3        0.2050        0.2612      0.3025       0.3228
    recall (all)     0.688         0.736       0.778        0.795

`local_expand` is best on the 75% of edges that belong to single-declaration
statements; the PPR variants are better on every statement that has more than
one answer, and `mass_expand` has the best recall in every bucket. Which to use
is an operating-point choice, not a tuning question -- see the note on GED in
:func:`local_expand`.

Gating between them needs a single/multi discriminator, and the best available
reaches AUC 0.69 (statement length and display-environment content, ranked
within project), which is not enough: every gate tried came out between its two
components rather than above them.
"""

import numpy as np

import numpy as np


def local_expand(score, assigned, module, position, delta=0.02, window=10,
                 cap=3, respect_claims=True):
    r"""Keep each statement's assigned declaration; add its near-tied neighbours.

    **The multi-assignment method that works.** Where :func:`semi_match` rebuilds
    the whole matching and has to be told, per project, how generous to be, this
    only ever *adds* to an assignment already made, under a threshold expressed
    relative to that statement's own top score -- so per-project scale cancels,
    which is exactly what sank the absolute `theta`.

    It is built on where co-assignment actually lives: of 229 co-assigned pairs
    across five projects, 225 are in the **same module** and 58% are within 3
    source positions. A statement formalised by several declarations is
    formalised by a *run* of them -- `covMatrix`, `covMatrix_apply`,
    `covMatrix_mulVec` -- so the neighbours of the assigned one are where to
    look, and the topic graph that was useless for discrimination is exactly
    right for grouping.

    A candidate joins the set when it is in the same module as the assignment,
    within `window` source positions, scores within `delta` of the assignment,
    and (with `respect_claims`) is not some other statement's assignment --
    only 10 declarations in five projects serve two statements, so treating the
    assignments as spoken for is nearly free.

    F2 against the assignment alone, `delta = 0.02`, `window = 10` chosen on the
    dev pair:

        project                  base F2   this     P      R    set   true
        ergodic-theory *          0.7951  0.8091  0.840  0.802  1.10  1.15
        brownian-motion *         0.7752  0.8063  0.786  0.812  1.11  1.07
        pfr                       0.6642  0.7166  0.682  0.726  1.29  1.21
        carleson                  0.4902  0.5451  0.596  0.534  1.25  1.40
        sphere-eversion           0.5297  0.5639  0.600  0.556  1.19  1.29
        localic-caratheodory      0.3333  0.3268  0.303  0.333  1.10  1.00
        POOLED                    0.7028  0.7319  0.745  0.729

    Five of six improve, the largest gain on the held-out set, and the pooled
    F2 gain is five times :func:`semi_match`'s.

    **It costs GED**, and that is not a defect to fix but the trade being made:
    755 -> 812, precision 0.805 -> 0.745 against recall 0.681 -> 0.729. F2
    weights recall four to one and GED weights a false positive exactly like a
    false negative, so any method that widens a set moves them in opposite
    directions. Optimise GED and the right number of predictions is one.

    `delta` is the parameter that matters; the dev surface is nearly flat in
    `window` (0.8001 to 0.8083 across 1..10 at `delta = 0.02`) and falls off
    sharply as `delta` grows (0.7373 at 0.2). Only *near-tied* neighbours are
    worth adding.
    """
    score = np.asarray(score, dtype=np.float64)
    module = np.asarray(module)
    position = np.asarray(position)
    claimed = set(int(a) for a in assigned) if respect_claims else set()

    out = []
    for i, a in enumerate(assigned):
        a = int(a)
        pred = [a]
        if position[a] >= 0:
            near = np.flatnonzero((module == module[a])
                                  & (np.abs(position - position[a]) <= window)
                                  & (position >= 0))
            extra = [int(c) for c in near
                     if int(c) != a and int(c) not in claimed
                     and score[i, int(c)] >= score[i, a] - delta]
            extra.sort(key=lambda c: -score[i, c])
            pred += extra[:cap]
        out.append(pred)
    return out


def ppr_expand(score, assigned, walk, delta=0.02, cap=3, mass_frac=0.05):
    r"""Expand along the PPR mass around the assignment, not a hand-drawn window.

    `walk` is `(declarations, statements)` -- personalised PageRank seeded at
    each statement's assigned declaration. Candidates are those the diffusion
    puts within `mass_frac` of the seed's own mass, kept when they also score
    within `delta` of the assignment.

    This is the same job :func:`local_expand` does with "same module, within 10
    source positions", handed to a diffusion instead. It is better where the
    hand-drawn rule is weakest -- F2 0.3025 against 0.2612 on statements with
    three or more declarations, and 0.6092 against 0.5920 on those with two --
    and worse on single-declaration statements, where it over-expands (mean set
    1.46 against 1.13) and every addition is a false positive by definition.

    Note what the mass is and is not good for: it orders cluster members well,
    and it says **nothing** about how many to take. Every summary of the mass
    distribution (entropy, count above a threshold, second-to-first ratio,
    self-mass) sits at AUC 0.47-0.50 for telling a single-declaration statement
    from a multi one. The diffusion around a lone declaration looks like the
    diffusion around a run of them, because the local graph reflects how the
    file is laid out rather than how the blueprint was written.
    """
    score = np.asarray(score, dtype=np.float64)
    out = []
    for i, a in enumerate(assigned):
        a = int(a)
        w = np.asarray(walk[:, i], dtype=np.float64).copy()
        seed_mass = w[a]
        w[a] = -np.inf
        cand = [int(c) for c in np.flatnonzero(w > mass_frac * seed_mass)
                if score[i, int(c)] >= score[i, a] - delta]
        cand.sort(key=lambda c: -w[c])
        out.append([a] + cand[:cap])
    return out


def mass_expand(score, assigned, walk, base=0.0, scale=0.4, cap=3, mass_frac=0.05):
    r"""`ppr_expand` with the score tolerance scaled by how firmly PPR places a candidate.

    A candidate is admitted when

        score[i, c] >= score[i, assigned] - (base + scale * mass_c / mass_seed)

    so a declaration the diffusion puts squarely in the seed's cluster may score
    further below the assignment and still count, while a peripheral one must
    nearly match it. The fixed tolerance in :func:`ppr_expand` admitted 0.82
    extra candidates on statements needing 2.86, while the diffusion was
    offering about ten -- the score gate, not the graph, was the binding
    constraint.

    Best on both multi buckets (F2 0.6491 at size 2, 0.3228 at size >=3) and the
    best recall of anything here in every bucket (0.905 / 0.646 / 0.291). It
    costs precision on single-declaration statements, which are 75% of edges.

    `base = 0.0, scale = 0.4` were chosen on the dev pair with a bucket-balanced
    objective; pooled dev is 90% single-declaration statements and selects a
    degenerate setting.
    """
    score = np.asarray(score, dtype=np.float64)
    out = []
    for i, a in enumerate(assigned):
        a = int(a)
        w = np.asarray(walk[:, i], dtype=np.float64)
        seed_mass = w[a]
        cand = []
        for c in np.flatnonzero(w > mass_frac * seed_mass):
            c = int(c)
            if c == a:
                continue
            allow = base + scale * (w[c] / seed_mass)
            if score[i, c] >= score[i, a] - allow:
                cand.append(c)
        cand.sort(key=lambda c: -w[c])
        out.append([a] + cand[:cap])
    return out


def seed_at(assigned, n_declarations):
    """Seed matrix for :func:`ppr.search.pagerank`: all mass on each assignment.

    `(declarations, statements)`, so `pagerank` returns a walk in the shape
    :func:`ppr_expand` and :func:`mass_expand` expect.
    """
    seeds = np.zeros((n_declarations, len(assigned)), dtype=np.float64)
    for i, a in enumerate(assigned):
        seeds[int(a), i] = 1.0
    return seeds


def set_metrics(pred, truth, rows):
    """precision / recall / F2 / GED for variable-sized predicted edge sets.

    The ranked-list metrics in :mod:`ppr.evaluate` take a cutoff; these
    predictions have no cutoff, which is the point of them.
    """
    tp = predicted = gold = 0
    for i in rows:
        want = set(int(x) for x in truth[i])
        got = set(int(x) for x in pred[i])
        tp += len(want & got)
        predicted += len(got)
        gold += len(want)
    precision = tp / predicted if predicted else 0.0
    recall = tp / gold if gold else 0.0
    f2 = (5 * precision * recall / (4 * precision + recall)
          if (precision + recall) else 0.0)
    return {"precision": precision, "recall": recall, "f2": f2,
            "ged": (predicted - tp) + (gold - tp),
            "tp": tp, "pred": predicted, "gold": gold,
            "mean_set": predicted / max(len(rows), 1)}
