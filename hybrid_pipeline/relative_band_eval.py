r"""Relative triage bands, selected leave-one-project-out by realized F2.

Band family: accept if score >= t_accept (absolute); reject if score <=
max(0.05, r * row_max) where row_max is the statement's best non-gated
candidate; gray otherwise. Every such band's gray zone lies inside the
(0.90, 0.05) gray zone, which Opus 5.5 has already judged on the six projects
and on Tao, so this uses cached verdicts only -- no LLM calls.

Selection for held-out project P: on P's five training projects, scored by
inner GBM-A models that never saw P or that project, compute realized
P/R/F2 (accept tier + cached LLM "match" verdicts) for every grid cell; pick
the cheapest cell (fewest LLM calls) whose realized F2 is within TOL of the
best. Same rule on an absolute grid for comparison. Training-project
candidates without a cached verdict count as LLM rejects (coverage reported).
Tao: the all-six selection (training = six projects, outer LOPO scores),
applied unchanged.

    .venv/bin/python hybrid_pipeline/relative_band_eval.py [--tol 0] [--model claude-opus-5]

Writes the selected bands to data/realized_f2_bands_<model>_tol<TOL>.json
(build_realized_f2_rows.py reads the "absolute" entry).
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "blueprint_generation"))
sys.path.insert(0, str(REPO / "hybrid_pipeline"))
import _pathsetup  # noqa: E402,F401

from dense_features_a import compute_dense_features  # noqa: E402
from hard_gates import gated_lean_mask, gated_nl_mask  # noqa: E402
from hungarian_match_a import score_dense_matrix  # noqa: E402
from nested_lopo import NestedLOPO, prf  # noqa: E402
from nested_triage import top_k  # noqa: E402
from npz_io import load_npz  # noqa: E402
from tao_transfer import DB, EXCLUDE_SUBKINDS, neo4j_truth  # noqa: E402

DATA = REPO / "hybrid_pipeline" / "data"
FLOOR = 0.05
TOL = 0.005
T_ACCEPT = (0.70, 0.80, 0.90)
REL = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)
ABS = (0.05, 0.10, 0.15)
COST_PER_CALL = {"six": 30.96 / 1376, "tao": 5.54 / 265}


def load_verdicts(pairs):
    """{(project, nl_row, lean_idx): is_match} from (gray-zone rows, cache) file pairs; earlier pairs win."""
    out = {}
    for rows_path, cache_path in pairs:
        if not (rows_path.exists() and cache_path.exists()):
            continue
        cache = json.loads(cache_path.read_text())
        for g in map(json.loads, open(rows_path, encoding="utf-8")):
            e = cache.get(f"{g['project']}|{g['nl_row']}", {})
            if e.get("status") != "ok":
                continue
            for c, v in zip(g["candidates"], e["verdict"]["candidates"]):
                out.setdefault((g["project"], int(g["nl_row"]), int(c["lean_idx"])), v["verdict"] == "match")
    return out


class Corpus:
    """Top-10 candidates and scores of one (project, score matrix), gated."""

    def __init__(self, project, S, nl_gate, lean_gate, true_edges):
        self.project, self.true = project, true_edges
        self.idx, self.vals = top_k(S, lean_gate, 10)
        self.rows = np.flatnonzero(~nl_gate)
        self.row_max = self.vals[:, 0]

    def outcome(self, t_acc, cut, verdicts):
        """cut(row) -> reject threshold. Returns (tp, fp, fn, calls, missing_verdicts)."""
        pred, calls, missing = set(), 0, 0
        for i in self.rows:
            thr = cut(self.row_max[i])
            gray_row = False
            for j, s in zip(self.idx[i].tolist(), self.vals[i].tolist()):
                if s >= t_acc:
                    pred.add((int(i), j))
                elif s > thr:
                    gray_row = True
                    v = verdicts.get((self.project, int(i), j))
                    if v is None:
                        missing += 1
                    elif v:
                        pred.add((int(i), j))
            calls += gray_row
        t = self.true
        return len(pred & t), len(pred - t), len(t - pred), calls, missing


def grid(kind):
    if kind == "relative":
        return [(a, r, (lambda m, r=r: max(FLOOR, r * m))) for a in T_ACCEPT for r in REL]
    return [(a, t, (lambda m, t=t: t)) for a in T_ACCEPT for t in ABS]


def select(corpora, kind, verdicts):
    cells = []
    for a, param, cut in grid(kind):
        tot = np.sum([c.outcome(a, cut, verdicts) for c in corpora], axis=0)
        cells.append(dict(t_accept=a, param=param, F2=prf(*tot[:3])[3], calls=int(tot[3]), cut=cut))
    best = max(c["F2"] for c in cells)
    ok = [c for c in cells if c["F2"] >= best - TOL]
    return min(ok, key=lambda c: (c["calls"], -c["F2"]))


def main():
    global TOL
    if "--tol" in sys.argv:
        TOL = float(sys.argv[sys.argv.index("--tol") + 1])
    model = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "claude-opus-5-5"
    short = {"claude-opus-5-5": "opus55", "claude-opus-5": "opus5"}[model]
    print(f"model: {model}; tolerance: cheapest cell within {TOL} F2 of the best")
    six_v = load_verdicts([(DATA / "nested_triage_gray_zone_fixed_0.90_0.05.jsonl", DATA / f"nested_{short}_cache_fixed_0.90_0.05.json"),
                           (DATA / "nested_triage_gray_zone.jsonl", DATA / f"nested_{short}_cache.json"),
                           (DATA / "inner_fill_gray_zone.jsonl", DATA / f"inner_fill_{short}_cache.json")])
    tao_v = load_verdicts([(DATA / "tao_gray_zone_fixed_0.90_0.05.jsonl", DATA / f"tao_{short}_cache_fixed_0.90_0.05.json"),
                           (DATA / "tao_gray_zone.jsonl", DATA / f"tao_{short}_cache.json")])
    eng = NestedLOPO(verbose=False)
    selections = {}

    def corpus(target, excluded):
        m = eng.meta[target]
        return Corpus(target, eng.a_scores(target, excluded), m["nl_gate"], m["lean_gate"], m["true_edges"])

    results = {}
    for kind in ("relative", "absolute"):
        tot, choices, missing_train = np.zeros(5, dtype=int), {}, 0
        for p in eng.projects:
            inner = [corpus(q, frozenset({p, q})) for q in eng.projects if q != p]
            cell = select(inner, kind, six_v)
            missing_train += int(np.sum([c.outcome(cell["t_accept"], cell["cut"], six_v)[4] for c in inner]))
            out = corpus(p, frozenset({p})).outcome(cell["t_accept"], cell["cut"], six_v)
            tot += np.array(out)
            choices[p] = (cell["t_accept"], cell["param"])
        P, R, F1, F2 = prf(*tot[:3])
        print(f"\n[{kind}] per-fold choices (t_accept, {'r' if kind == 'relative' else 't_reject'}): {choices}")
        print(f"  six projects: P={P:.4f} R={R:.4f} F1={F1:.4f} F2={F2:.4f}  calls={tot[3]} "
              f"(~${tot[3] * COST_PER_CALL['six']:.2f})  held-out gray candidates without a verdict: {tot[4]}  "
              f"(training-side: {missing_train})")
        results[kind] = (P, R, F1, F2, tot[3])

        # Tao: all-six selection on outer LOPO scores, applied unchanged
        cell = select([corpus(q, frozenset({q})) for q in eng.projects], kind, six_v)
        selections[kind] = {"per_fold": choices, "all_six": [cell["t_accept"], cell["param"]]}
        z = load_npz(DB)
        model, cal, cols = eng.a_model(frozenset())
        feats, _, _ = compute_dense_features(DB)
        S = score_dense_matrix(model, cal, cols, feats).astype(np.float32)
        truth_all, subkind = neo4j_truth()
        row_of = {str(n): i for i, n in enumerate(z["nl_id"])}
        col_of = {str(n): j for j, n in enumerate(z["lean_name"])}
        core = {(row_of[n], col_of[l]) for n, l in truth_all
                if subkind.get(n, "") not in EXCLUDE_SUBKINDS and n in row_of and l in col_of}
        kind_of = {i: str(k).lower() for i, k in enumerate(z["nl_kind"])}
        tao = Corpus(DB, S, gated_nl_mask(z["nl_kind"]), gated_lean_mask(z["lean_name"], z["lean_kind"]), core)
        # core framing: drop predictions on excluded-subkind rows
        tao.rows = np.array([i for i in tao.rows if kind_of[int(i)] not in EXCLUDE_SUBKINDS])
        tp, fp, fn, calls, miss = tao.outcome(cell["t_accept"], cell["cut"], tao_v)
        P, R, F1, F2 = prf(tp, fp, fn)
        print(f"  Tao with all-six pick (t_accept={cell['t_accept']}, {cell['param']}): P={P:.4f} R={R:.4f} "
              f"F1={F1:.4f} F2={F2:.4f}  calls={calls} (~${calls * COST_PER_CALL['tao']:.2f})  missing verdicts: {miss}")

    out = DATA / f"realized_f2_bands_{short}_tol{TOL:g}.json"
    out.write_text(json.dumps(selections, indent=1))
    print(f"\nwrote {out.name}")


if __name__ == "__main__":
    main()
