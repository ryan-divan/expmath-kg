"""
Category B: FL-FL sibling relationship -- do two DIFFERENT Lean declarations
j1, j2 formalize the SAME NL node? (notes/nl_fl_signal_inventory.md section
B, extended by section H).

Live signals only: dep_cosine(dependency_refs), source/declaration-order
proximity, proof-length parity. same_section/namespace scope is dropped
("mostly doesn't pan out" per the notes doc); graph_ppr is out of scope for
this category entirely (the notes doc itself notes it's actually an NL-FL
pairwise feature, filed under B only because that's where the Mathlib-
dependency discussion already lived).

True sibling pairs come directly from the npz `truth` arrays: any two
distinct column indices that co-occur in the same truth[i] are, by
definition, two local FL declarations both citing NL row i in a \\lean{a,b}
tag -- no Neo4j FORMALIZES lookup needed. Negatives are random pairs drawn
from the same module (the notes doc's own "same-module random-pair
baseline"), excluding any pair that is a true sibling for *any* NL row.

proof-length parity is a reframing of the notes doc's original idea. That
entry measured NL-proof-length vs. a *single* Lean declaration's proof
length -- a pairwise (NL,FL) correlation, not a property of two FL
declarations relative to each other, so it doesn't transfer directly into a
FL-FL feature. The adaptation used here: two declarations that are true
siblings should have proof lengths on a similar order of magnitude to each
other (both are pieces of the same underlying result), so the feature is
negative absolute difference of log-proof-length between j1 and j2. This is
a genuine reinterpretation, not the exact quantity the notes doc tested --
flagged here so it isn't mistaken for a re-verification of that entry.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import itertools
import math
import random

import pandas as pd

from lean_source_features import load_project_declarations, pair_metrics
from npz_io import PROJECTS, REPO_ROOT, load_npz

SEED = 0
NEGATIVES_PER_POSITIVE = 4


def build_module_order_ranks(decls):
    by_module = {}
    for (module, name), info in decls.items():
        if info["is_generated"] or info["order_line"] is None:
            continue
        by_module.setdefault(module, []).append((info["order_line"], name))
    ranks = {}
    for module, items in by_module.items():
        items.sort()
        for rank, (_, name) in enumerate(items):
            ranks[(module, name)] = rank
    return ranks


def pair_features(key1, key2, decls, order_ranks):
    info1, info2 = decls[key1], decls[key2]
    metrics = pair_metrics(
        len(info1["dependency_refs"] & info2["dependency_refs"]),
        len(info1["dependency_refs"]),
        len(info2["dependency_refs"]),
    )
    dep_cosine = metrics["cosine"]

    same_module = key1[0] == key2[0]
    order_proximity = 0.0
    if same_module and key1 in order_ranks and key2 in order_ranks:
        order_proximity = 1.0 / (1.0 + abs(order_ranks[key1] - order_ranks[key2]))

    proof_length_parity = 0.0
    l1, l2 = info1["proof_length"], info2["proof_length"]
    if l1 and l2:
        proof_length_parity = -abs(math.log1p(l1) - math.log1p(l2))

    return dep_cosine, order_proximity, proof_length_parity


def build_project(project, rng):
    d = load_npz(project)
    lean_name = d["lean_name"]
    lean_module = d["lean_module"]
    truth = d["truth"]
    keys = [(lean_module[j], lean_name[j]) for j in range(len(lean_name))]

    decls = load_project_declarations(project)
    order_ranks = build_module_order_ranks(decls)

    true_pairs = set()
    for matches in truth:
        for j1, j2 in itertools.combinations(sorted(int(c) for c in matches), 2):
            true_pairs.add((j1, j2))

    module_to_indices = {}
    for j, mod in enumerate(lean_module):
        module_to_indices.setdefault(mod, []).append(j)

    rows = []
    skipped = 0
    for j1, j2 in true_pairs:
        if keys[j1] not in decls or keys[j2] not in decls:
            skipped += 1
            continue
        dep_cosine, order_prox, proof_parity = pair_features(keys[j1], keys[j2], decls, order_ranks)
        rows.append({
            "database": project, "a": lean_name[j1], "b": lean_name[j2],
            "dep_cosine": dep_cosine, "order_proximity": order_prox,
            "proof_length_parity": proof_parity, "label": 1,
        })

    n_negatives_needed = len(true_pairs) * NEGATIVES_PER_POSITIVE
    candidate_modules = [m for m, idxs in module_to_indices.items() if len(idxs) >= 2]
    n_added = 0
    attempts = 0
    while n_added < n_negatives_needed and candidate_modules and attempts < n_negatives_needed * 50:
        attempts += 1
        mod = rng.choice(candidate_modules)
        j1, j2 = rng.sample(module_to_indices[mod], 2)
        j1, j2 = sorted((j1, j2))
        if (j1, j2) in true_pairs:
            continue
        if keys[j1] not in decls or keys[j2] not in decls:
            continue
        dep_cosine, order_prox, proof_parity = pair_features(keys[j1], keys[j2], decls, order_ranks)
        rows.append({
            "database": project, "a": lean_name[j1], "b": lean_name[j2],
            "dep_cosine": dep_cosine, "order_proximity": order_prox,
            "proof_length_parity": proof_parity, "label": 0,
        })
        n_added += 1

    return pd.DataFrame(rows)


def build_all():
    # One generator per project: with a shared one, how many draws a project
    # consumes depends on its truth, so a held-out project's labels would
    # reshuffle which negatives every later training project gets.
    return pd.concat([build_project(p, random.Random(f"{SEED}-{p}")) for p in PROJECTS], ignore_index=True)


CATEGORICAL_COLS = []
NUMERIC_FEATURE_COLS = ["dep_cosine", "order_proximity", "proof_length_parity"]
MONOTONE_MAP = {"dep_cosine": 1, "order_proximity": 1, "proof_length_parity": 1}

if __name__ == "__main__":
    df = build_all()
    df.to_csv(REPO_ROOT / "formalizes_gbm_v2" / "category_b.csv", index=False)
    print(df.shape)
    print(df.groupby(["database", "label"]).size())
