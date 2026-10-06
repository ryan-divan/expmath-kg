"""
Leave-one-project-out selection of the hybrid pipeline's triage band
(t_accept, t_reject), nested inside each fold, and its realised score from
the LLM verdicts already on file.

For held-out project P, the band is chosen on P's five training projects,
each scored by a GBM-A that never saw P or that project (nested_lopo.py's
inner models), by the rule config.py states: the cheapest grid point (fewest
gray-zone candidates per non-gated NL row) whose perfect-oracle precision
AND recall both beat the deterministic pipeline on the same training
projects (that pipeline at the thresholds fold P itself selects). Oracle F2
alone cannot select a band: it only grows as the gray zone widens.

The chosen band is then applied once to P (scored by the ordinary LOPO
GBM-A). Every gray-zone candidate it routes to the LLM is written to
data/nested_triage_gray_zone.jsonl -- the complete input for a fresh LLM run
under the nested bands (no LLM call happens here).

For an interim number only, the gray zone is also scored with an existing
verdict file: a candidate that file never judged (outside the 0.90/0.05
band it was run on, or an errored call) is reported both rejected (lower
bound) and decided correctly (oracle upper bound). Those verdicts were made
alongside the 0.90/0.05 band's co-candidates, so they are not a substitute
for the fresh run.

    python nested_triage.py [--verdicts data/claude_verdicts_claude_opus_5.jsonl]
"""
from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent / "scripts" / "blueprint_generation"))
import _pathsetup  # noqa: F401

import argparse
import json

import numpy as np
import pandas as pd

import config
from nested_lopo import NestedLOPO, prf
from npz_io import load_jsonl_df, load_npz
from score_and_triage import triage_project

T_ACCEPT_VALUES = (0.99, 0.95, 0.90, 0.80, 0.70)
T_REJECT_VALUES = (0.30, 0.15, 0.05, 0.02, 0.01)
BAND_GRID = [(a, r) for a in T_ACCEPT_VALUES for r in T_REJECT_VALUES]


def top_k(prob, lean_gate, k):
    real = np.flatnonzero(~lean_gate)
    sub = prob[:, real]
    k = min(k, sub.shape[1])
    idx = np.argpartition(-sub, kth=k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(sub, idx, axis=1)
    order = np.argsort(-vals, axis=1)
    return real[np.take_along_axis(idx, order, axis=1)], np.take_along_axis(vals, order, axis=1)


class Triage:
    def __init__(self, engine):
        self.engine = engine
        self._top = {}

    def tiers(self, target, excluded, t_accept, t_reject):
        """(accept edges, gray edges, n non-gated NL rows) for one band."""
        key = (target, excluded)
        if key not in self._top:
            m = self.engine.meta[target]
            self._top[key] = top_k(self.engine.a_scores(target, excluded), m["lean_gate"], config.TOP_K)
        idx, vals = self._top[key]
        nl_gate = self.engine.meta[target]["nl_gate"]
        accept, gray = set(), set()
        for i in np.flatnonzero(~nl_gate):
            for j, p in zip(idx[i].tolist(), vals[i].tolist()):
                if p >= t_accept:
                    accept.add((int(i), int(j)))
                elif p > t_reject:
                    gray.add((int(i), int(j)))
        return accept, gray, int((~nl_gate).sum())

    def oracle_counts(self, target, excluded, band):
        accept, gray, n_rows = self.tiers(target, excluded, *band)
        true = self.engine.meta[target]["true_edges"]
        pred = accept | (gray & true)
        return len(pred & true), len(pred - true), len(true - pred), len(gray), n_rows

    def select_band(self, pairs, det_p, det_r):
        """Cheapest band whose pooled oracle P and R beat (det_p, det_r)."""
        rows = []
        for band in BAND_GRID:
            tp = fp = fn = n_gray = n_rows = 0
            for target, excluded in pairs:
                a, b, c, g, n = self.oracle_counts(target, excluded, band)
                tp += a; fp += b; fn += c; n_gray += g; n_rows += n
            p, r, _, f2 = prf(tp, fp, fn)
            rows.append(dict(band=band, P=p, R=r, F2=f2, gray_per_row=n_gray / n_rows, beats=(p > det_p and r > det_r)))
        df = pd.DataFrame(rows)
        ok = df[df.beats].sort_values(["gray_per_row", "F2"], ascending=[True, False])
        if len(ok):
            return ok.iloc[0]["band"], True
        return df.sort_values(["F2", "gray_per_row"], ascending=[False, True]).iloc[0]["band"], False


def load_verdicts(path):
    """(project, nl_row, lean_idx) -> True (match) / False (anything else),
    only for candidates the file actually judged."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            verdict = row.get("verdict") or {}
            for c, v in zip(row["candidates"], verdict.get("candidates") or []):
                out[(row["project"], int(row["nl_row"]), int(c["lean_idx"]))] = v.get("verdict") == "match"
    return out


def realised(engine, triage, project, band, verdicts):
    accept, gray, _ = triage.tiers(project, frozenset({project}), *band)
    true = engine.meta[project]["true_edges"]
    judged_match = {e for e in gray if verdicts.get((project, *e)) is True}
    unjudged = {e for e in gray if (project, *e) not in verdicts}
    low = accept | judged_match
    high = low | (unjudged & true)
    count = lambda pred: (len(pred & true), len(pred - true), len(true - pred))
    return count(low), count(high), unjudged, gray


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", default=str(config.DATA_DIR / "claude_verdicts_claude_opus_5.jsonl"))
    ap.add_argument("--fixed-band", type=float, nargs=2, metavar=("T_ACCEPT", "T_REJECT"), default=None,
                    help="use this band for every fold instead of selecting it; outputs get a _fixed_* suffix")
    args = ap.parse_args()
    verdicts = load_verdicts(args.verdicts)
    tag = "" if args.fixed_band is None else f"_fixed_{args.fixed_band[0]:.2f}_{args.fixed_band[1]:.2f}"

    engine = NestedLOPO()
    triage = Triage(engine)
    rows, gray_out = [], []
    for p in engine.projects:
        inner = [(q, frozenset({p, q})) for q in engine.projects if q != p]
        (t_a, t_b), _ = engine.select(inner)
        det = prf(*map(sum, zip(*(engine.counts(q, ex, t_a, t_b) for q, ex in inner))))
        if args.fixed_band is None:
            band, satisfied = triage.select_band(inner, det[0], det[1])
        else:
            band, satisfied = tuple(args.fixed_band), "fixed"
        (lo_tp, lo_fp, lo_fn), (hi_tp, hi_fp, hi_fn), unjudged, gray = realised(engine, triage, p, band, verdicts)
        gray_out += [dict(project=p, nl_row=i, lean_idx=j, t_accept=band[0], t_reject=band[1])
                     for i, j in sorted(gray)]
        n_calls = len({i for i, _ in gray})
        rows.append(dict(database=p, t_accept=band[0], t_reject=band[1], rule_satisfied=satisfied,
                         det_P=det[0], det_R=det[1], llm_rows=n_calls, unjudged=len(unjudged),
                         tp=lo_tp, fp=lo_fp, fn=lo_fn, tp_oracle_unjudged=hi_tp, fp_oracle_unjudged=hi_fp,
                         fn_oracle_unjudged=hi_fn))
        engine.log(f"fold {p}: band=({band[0]:.2f}, {band[1]:.2f}) rule_satisfied={satisfied} "
                   f"unjudged gray candidates={len(unjudged)}")

    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    lo = prf(df.tp.sum(), df.fp.sum(), df.fn.sum())
    hi = prf(df.tp_oracle_unjudged.sum(), df.fp_oracle_unjudged.sum(), df.fn_oracle_unjudged.sum())
    print(f"INTERIM, old verdicts, unjudged rejected  P={lo[0]:.4f} R={lo[1]:.4f} F1={lo[2]:.4f} F2={lo[3]:.4f}")
    print(f"INTERIM, old verdicts, unjudged oracle   P={hi[0]:.4f} R={hi[1]:.4f} F1={hi[2]:.4f} F2={hi[3]:.4f}")
    print(f"fresh-run gray zone: {len(gray_out)} candidates on "
          f"{len({(g['project'], g['nl_row']) for g in gray_out})} NL rows (one LLM call per row); "
          f"{df.unjudged.sum()} of them have no verdict in {args.verdicts}")

    fixed = [realised(engine, triage, p, (0.90, 0.05), verdicts) for p in engine.projects]
    fx = prf(*map(sum, zip(*(f[0] for f in fixed))))
    print(f"for reference, fixed (0.90, 0.05) band, same gates/verdicts: P={fx[0]:.4f} R={fx[1]:.4f} "
          f"F1={fx[2]:.4f} F2={fx[3]:.4f}  (unjudged: {sum(len(f[2]) for f in fixed)})")

    df.to_csv(config.DATA_DIR / f"nested_triage_results{tag}.csv", index=False)

    # Prompt-ready rows for the fresh LLM run, built by score_and_triage's own
    # triage_project at each fold's band (same rows/candidates as `gray` above).
    accept_out, prompt_rows = [], []
    for r in rows:
        p = r["database"]
        d = load_npz(p)
        accept_rows, gray_rows, _ = triage_project(
            p, engine.a_scores(p, frozenset({p})), d["truth"], d["nl_text"], d["nl_kind"],
            d["lean_name"], d["lean_kind"], load_jsonl_df(p), t_accept=r["t_accept"], t_reject=r["t_reject"],
        )
        accept_out += accept_rows
        prompt_rows += [{**g, "t_accept": r["t_accept"], "t_reject": r["t_reject"]} for g in gray_rows]
    assert {(g["project"], g["nl_row"], c["lean_idx"]) for g in prompt_rows for c in g["candidates"]} == \
        {(g["project"], g["nl_row"], g["lean_idx"]) for g in gray_out}
    pd.DataFrame(accept_out).to_csv(config.DATA_DIR / f"nested_accept_tier{tag}.csv", index=False)
    with open(config.DATA_DIR / f"nested_triage_gray_zone{tag}.jsonl", "w", encoding="utf-8") as f:
        for g in prompt_rows:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(f"wrote {len(accept_out)} accept-tier edges -> nested_accept_tier{tag}.csv, "
          f"{len(prompt_rows)} prompt rows -> nested_triage_gray_zone{tag}.jsonl")


if __name__ == "__main__":
    main()
