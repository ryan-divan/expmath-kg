"""
Fully nested leave-one-project-out evaluation of the deterministic pipeline
(GBM-A -> gated Hungarian with abstention -> joint-GBM-flagged second slot).

Everything learned from labels is fit inside the fold:

  - GBM-A, GBM-B and the joint GBM are trained only on the fold's training
    projects, with sample weights (and the joint model's NaN fill values)
    computed on those rows.
  - The joint model's training table is rebuilt for each training project R
    from a GBM-A and GBM-B that never saw R (nor the held-out project), so
    its score features are out-of-sample exactly as they are at test time.
  - The thresholds (t_a, t_b) are chosen for held-out project P by grid
    search on P's five training projects, each scored by an inner model that
    never saw P or that project; the chosen pair is applied once to P.
  - Hard gates are fixed a priori (hard_gates.py), so no fold reads labels
    to build them.

Every model is indexed by the set of projects it must not see. For outer
fold P that is {P}; for inner project Q of fold P it is {P, Q}; and the
joint model for that inner fold is trained on rows of each remaining R
built from models excluding {P, Q, R}. 41 GBM-A fits in total.

Also reports the operating point the same procedure picks when all six
projects are available (plain LOPO over six) -- the thresholds a model
fitted to all six projects should ship with.

Usage: python nested_lopo.py   (or hungarian_match_a.py, which calls run())
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import time

import numpy as np
import pandas as pd

from dense_features_a import compute_dense_features
from hard_gates import gated_lean_mask, gated_nl_mask
from hungarian_match_a import DATA_DIR, evaluate_project, hungarian_assign, score_dense_matrix, train_fold_model
from npz_io import PROJECTS, load_npz
from second_slot_common import build_joint_rows, predict_joint, rigorous_second_pass, train_b_model, train_joint_model

GRID = tuple(round(float(x), 2) for x in np.arange(0.0, 0.95 + 1e-9, 0.05))


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    f2 = 5 * p * r / (4 * p + r) if 4 * p + r else 0.0
    return p, r, f1, f2


class NestedLOPO:
    def __init__(self, projects=PROJECTS, grid=GRID, verbose=True):
        self.projects = list(projects)
        self.grid = grid
        self.verbose = verbose
        self.t0 = time.perf_counter()
        self.base_a = pd.read_csv(DATA_DIR / "category_a.csv")
        self.meta = {}
        for p in self.projects:
            d = load_npz(p)
            self.meta[p] = dict(
                truth=d["truth"],
                true_edges={(i, int(j)) for i, m in enumerate(d["truth"]) for j in m},
                nl_gate=gated_nl_mask(d["nl_kind"]),
                lean_gate=gated_lean_mask(d["lean_name"], d["lean_kind"]),
                n_lean=len(d["lean_name"]),
            )
        self._features, self._a_models, self._a_scores = {}, {}, {}
        self._b_models, self._joint_rows, self._joint_models, self._joint_scores = {}, {}, {}, {}
        self._primary = {}

    def log(self, msg):
        if self.verbose:
            print(f"[{time.perf_counter() - self.t0:6.0f}s] {msg}", flush=True)

    # ---- models, each keyed by the frozenset of projects it must not see ----

    def features(self, project):
        if project not in self._features:
            features, cols, _ = compute_dense_features(project)
            self._features[project] = (features, cols)
        return self._features[project]

    def a_model(self, excluded):
        if excluded not in self._a_models:
            self._a_models[excluded] = train_fold_model(self.base_a, excluded)
            self.log(f"GBM-A without {sorted(excluded)}")
        return self._a_models[excluded]

    def a_scores(self, target, excluded):
        assert target in excluded
        key = (target, excluded)
        if key not in self._a_scores:
            model, calibrator, cols = self.a_model(excluded)
            features, dense_cols = self.features(target)
            assert dense_cols == cols, (dense_cols, cols)
            self._a_scores[key] = score_dense_matrix(model, calibrator, cols, features).astype(np.float32)
        return self._a_scores[key]

    def b_model(self, excluded):
        if excluded not in self._b_models:
            self._b_models[excluded] = train_b_model(excluded)
        return self._b_models[excluded]

    def joint_rows(self, target, excluded):
        key = (target, excluded)
        if key not in self._joint_rows:
            m = self.meta[target]
            self._joint_rows[key] = build_joint_rows(
                target, self.a_scores(target, excluded), self.b_model(excluded),
                nl_gate=m["nl_gate"], lean_gate=m["lean_gate"],
            )
        return self._joint_rows[key]

    def joint_model(self, excluded):
        if excluded not in self._joint_models:
            train_rows = pd.concat(
                [self.joint_rows(r, excluded | {r}) for r in self.projects if r not in excluded],
                ignore_index=True,
            )
            self._joint_models[excluded] = train_joint_model(train_rows)
        return self._joint_models[excluded]

    def joint_scores(self, target, excluded):
        key = (target, excluded)
        if key not in self._joint_scores:
            rows = self.joint_rows(target, excluded)
            self._joint_scores[key] = pd.DataFrame({
                "nl_row": rows["nl_row"].to_numpy(),
                "joint_score": predict_joint(self.joint_model(excluded), rows),
            })
        return self._joint_scores[key]

    def lopo_joint_table(self):
        """Ordinary (one-level) LOPO joint scores for every project, as one
        DataFrame [database, nl_row, x_j, y_j, joint_score] -- what the
        diagnostic scripts (threshold sweep, greedy-vs-rigorous) read."""
        parts = []
        for p in self.projects:
            excluded = frozenset({p})
            rows = self.joint_rows(p, excluded)[["database", "nl_row", "x_j", "y_j"]].copy()
            rows["joint_score"] = self.joint_scores(p, excluded)["joint_score"].to_numpy()
            parts.append(rows)
        return pd.concat(parts, ignore_index=True)

    # ---- pipeline ----

    def primary(self, target, excluded, t_a):
        key = (target, excluded, t_a)
        if key not in self._primary:
            m = self.meta[target]
            a = hungarian_assign(self.a_scores(target, excluded).copy(), threshold=t_a,
                                 nl_gate=m["nl_gate"], lean_gate=m["lean_gate"])
            self._primary[key] = (set(a.items()), set(a.values()))
        return self._primary[key]

    def edges(self, target, excluded, t_a, t_b):
        primary_edges, used = self.primary(target, excluded, t_a)
        js = self.joint_scores(target, excluded)
        flagged = js[js["joint_score"] > t_b]
        m = self.meta[target]
        second = rigorous_second_pass(flagged, self.a_scores(target, excluded), used, m["n_lean"], t_a,
                                      nl_gate=m["nl_gate"], lean_gate=m["lean_gate"])
        return primary_edges | set(second.items())

    def counts(self, target, excluded, t_a, t_b):
        e = self.edges(target, excluded, t_a, t_b)
        t = self.meta[target]["true_edges"]
        return len(e & t), len(e - t), len(t - e)

    def select(self, pairs):
        """(t_a, t_b) maximizing pooled F2 over pairs [(target, excluded)].
        Ties keep the first cell in grid order (smallest t_a, then t_b)."""
        best, best_cell = -1.0, None
        for t_a in self.grid:
            for t_b in self.grid:
                tp = fp = fn = 0
                for target, excluded in pairs:
                    a, b, c = self.counts(target, excluded, t_a, t_b)
                    tp += a; fp += b; fn += c
                f2 = prf(tp, fp, fn)[3]
                if f2 > best + 1e-12:
                    best, best_cell = f2, (t_a, t_b)
        return best_cell, best

    def run(self):
        """Returns (per-project DataFrame for the nested evaluation,
        all-six operating point (t_a, t_b))."""
        results = []
        for p in self.projects:
            inner = [(q, frozenset({p, q})) for q in self.projects if q != p]
            (t_a, t_b), inner_f2 = self.select(inner)
            edges = self.edges(p, frozenset({p}), t_a, t_b)
            r = evaluate_project(p, edges, self.meta[p]["truth"])
            r.update(n_lean=self.meta[p]["n_lean"], t_a=t_a, t_b=t_b, inner_f2=inner_f2)
            results.append(r)
            self.log(f"fold {p}: t_a={t_a:.2f} t_b={t_b:.2f} (inner F2 {inner_f2:.4f})  "
                     f"P={r['precision']:.4f} R={r['recall']:.4f}")
        all_six, all_six_f2 = self.select([(q, frozenset({q})) for q in self.projects])
        self.log(f"all-six LOPO operating point: t_a={all_six[0]:.2f} t_b={all_six[1]:.2f} (F2 {all_six_f2:.4f})")
        return pd.DataFrame(results), all_six


def main():
    df, all_six = NestedLOPO().run()
    tp, fp, fn = df["tp"].sum(), df["fp"].sum(), df["fn"].sum()
    p, r, f1, f2 = prf(tp, fp, fn)
    print(df[["database", "t_a", "t_b", "tp", "fp", "fn", "precision", "recall"]].to_string(index=False))
    print(f"POOLED  TP={tp} FP={fp} FN={fn}  P={p:.4f} R={r:.4f} F1={f1:.4f} F2={f2:.4f}")
    print(f"all-six operating point: t_a={all_six[0]:.2f} t_b={all_six[1]:.2f}")
    return df, all_six


if __name__ == "__main__":
    main()
