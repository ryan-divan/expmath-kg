"""
Table III: the six-project pipelines applied unchanged to Tao's Analysis I
(`tao-analysis`), scored as before against the database's :FORMALIZES edges on
the "core" framing -- NL statements of subkind exercise/exer/example/examples
dropped from both truth (988 -> 545 edges) and predictions.

Nothing is fit or tuned on Tao. Every model and threshold is what the
leave-one-project-out procedure picks when all six projects are available:

  cosine         all pairs with Lean Finder cosine > tau, tau = 0.874 (the
                 all-six pick of baselines/cosine_threshold_lopo.py)
  deterministic  GBM-A fit on all six; hard gates (hard_gates.py, a priori);
                 Hungarian with abstention at t_a = 0.05; joint model fit on
                 all six (nested_lopo.NestedLOPO.joint_model(frozenset()));
                 second slot for rows with joint score > t_b = 0.15
  hybrid         triage band chosen over all six by config.py's rule (cheapest
                 band whose oracle P and R beat the deterministic pipeline);
                 accept tier + Opus 5.5 verdicts on the gray zone (same prompt,
                 markup stripping and settings as run_nested_opus55.py)

Tao has no leanblueprint source, so its statements have no NL proof text
(proof_length = 0, has_similarly = 0) -- the pipeline's normal value for a
statement without a proof, not a Tao-specific setting. Lean-side joint features
come from analysis-main/kg.

    python tao_transfer.py prepare      # cosine + deterministic scores, hybrid gray zone
    python tao_transfer.py run          # LLM calls (cached, resumable)
    python tao_transfer.py judge        # optional: LLM judge on every statement (not in the paper)
    python tao_transfer.py score        # all rows
"""
from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent / "scripts" / "blueprint_generation"))
import _pathsetup  # noqa: F401

import argparse
import json
import os

import numpy as np
import pandas as pd

import config
from dense_features_a import compute_dense_features
from hard_gates import gated_lean_mask, gated_nl_mask
from hungarian_match_a import (NULL_THRESHOLD_PROB, SECOND_SLOT_THRESHOLD_PROB, hungarian_assign,
                               score_dense_matrix)
from nested_lopo import NestedLOPO, prf
from nested_triage import Triage
from npz_io import REPO_ROOT, load_jsonl_df, load_npz
from second_slot_common import build_joint_rows, predict_joint, rigorous_second_pass
from score_and_triage import triage_project

DB = "tao-analysis"
COSINE_TAU = 0.874
EXCLUDE_SUBKINDS = {"exercise", "exer", "example", "examples"}

OUT = config.DATA_DIR
EDGES_PATH = OUT / "tao_edges.json"
ACCEPT_PATH = OUT / "tao_accept_tier.csv"
GRAY_PATH = OUT / "tao_gray_zone.jsonl"
CACHE_PATH = OUT / "tao_opus55_cache.json"
RESULTS_PATH = OUT / "tao_results.csv"
FIXED_BAND = None  # set by --band
MODEL = "claude-opus-5-5"  # set by --model
JUDGE_ROWS_PATH = OUT / "tao_judge_candidates.jsonl"
JUDGE_CACHE_PATH = OUT / "tao_judge_opus55_cache.json"


TRUTH_SNAPSHOT = OUT / "tao_truth_snapshot.json"


def neo4j_truth():
    """(nl_id, lean_name) pairs of every :FORMALIZES edge, and nl_id -> subkind.
    Read from the tao-analysis database; each successful read refreshes a local
    snapshot, which is used when the database is unavailable."""
    import dotenv
    from neo4j import GraphDatabase
    from neo4j.exceptions import ServiceUnavailable
    dotenv.load_dotenv(REPO_ROOT / ".env")
    try:
        drv = GraphDatabase.driver(os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
        try:
            with drv.session(database=DB) as s:
                rows = [dict(r) for r in s.run("MATCH (l:LeanDeclaration)-[:FORMALIZES]->(n:NaturalLanguageEntity) "
                                               "RETURN l.name AS lean_name, n.id AS nl_id, n.subkind AS subkind")]
        finally:
            drv.close()
        TRUTH_SNAPSHOT.write_text(json.dumps(rows))
    except ServiceUnavailable:
        if not TRUTH_SNAPSHOT.exists():
            raise
        print(f"Neo4j unavailable; using {TRUTH_SNAPSHOT.name}")
        rows = json.loads(TRUTH_SNAPSHOT.read_text())
    return ({(r["nl_id"], r["lean_name"]) for r in rows},
            {r["nl_id"]: (r["subkind"] or "").lower() for r in rows})


def prepare():
    z = load_npz(DB)
    nl_gate = gated_nl_mask(z["nl_kind"])
    lean_gate = gated_lean_mask(z["lean_name"], z["lean_kind"])
    engine = NestedLOPO()
    everything = frozenset()

    # ---- cosine ----
    cos = z["cos"].astype(np.float32)
    cosine_edges = [(int(i), int(j)) for i, j in zip(*np.nonzero(cos > COSINE_TAU))]

    # ---- deterministic: all-six GBM-A, gates, Hungarian, all-six joint model ----
    model, calibrator, cols = engine.a_model(everything)
    features, dense_cols, _ = compute_dense_features(DB)
    assert dense_cols == cols, (dense_cols, cols)
    S = score_dense_matrix(model, calibrator, cols, features).astype(np.float32)
    primary = hungarian_assign(S.copy(), threshold=NULL_THRESHOLD_PROB, nl_gate=nl_gate, lean_gate=lean_gate)
    rows = build_joint_rows(DB, S, engine.b_model(everything), nl_gate=nl_gate, lean_gate=lean_gate)
    rows["joint_score"] = predict_joint(engine.joint_model(everything), rows)
    flagged = rows[rows["joint_score"] > SECOND_SLOT_THRESHOLD_PROB]
    second = rigorous_second_pass(flagged, S, set(primary.values()), S.shape[1], NULL_THRESHOLD_PROB,
                                  nl_gate=nl_gate, lean_gate=lean_gate)
    det_edges = sorted(set(primary.items()) | set(second.items()))
    engine.log(f"deterministic: {len(primary)} primary + {len(second)} second-slot edges "
               f"({len(flagged)} rows flagged)")

    # ---- hybrid: all-six triage band, then Tao's accept tier and gray zone ----
    lopo = [(q, frozenset({q})) for q in engine.projects]
    det = prf(*map(sum, zip(*(engine.counts(q, ex, NULL_THRESHOLD_PROB, SECOND_SLOT_THRESHOLD_PROB)
                             for q, ex in lopo))))
    if FIXED_BAND is None:
        band, satisfied = Triage(engine).select_band(lopo, det[0], det[1])
    else:
        band, satisfied = FIXED_BAND, "fixed"
    engine.log(f"triage band: t_accept={band[0]:.2f} t_reject={band[1]:.2f} (rule satisfied: {satisfied})")
    accept_rows, gray_rows, counts = triage_project(
        DB, S, z["truth"], z["nl_text"], z["nl_kind"], z["lean_name"], z["lean_kind"], load_jsonl_df(DB),
        t_accept=band[0], t_reject=band[1],
    )
    pd.DataFrame(accept_rows).to_csv(ACCEPT_PATH, index=False)
    with open(GRAY_PATH, "w", encoding="utf-8") as f:
        for g in gray_rows:
            f.write(json.dumps({**g, "t_accept": float(band[0]), "t_reject": float(band[1])},
                               ensure_ascii=False) + "\n")
    print(f"hybrid: {counts['n_accept']} accepted, {counts['n_gray']} gray candidates on {len(gray_rows)} rows "
          f"(one LLM call each), {counts['n_reject']} rejected")

    EDGES_PATH.write_text(json.dumps({
        "cosine": cosine_edges, "deterministic": [[int(i), int(j)] for i, j in det_edges],
        "settings": {"cosine_tau": COSINE_TAU, "t_a": NULL_THRESHOLD_PROB, "t_b": SECOND_SLOT_THRESHOLD_PROB,
                     "t_accept": float(band[0]), "t_reject": float(band[1])},
    }))
    print(f"wrote {EDGES_PATH.name}, {ACCEPT_PATH.name}, {GRAY_PATH.name}")


def run(concurrency):
    import run_nested_opus55 as r55
    r55.configure(MODEL)
    r55.CACHE_PATH = CACHE_PATH
    rows = [json.loads(line) for line in open(GRAY_PATH, encoding="utf-8")]
    cache = r55.load_cache()
    r55.run(rows, cache, concurrency)
    r55.usage_report(cache)


def _judge_runner():
    _sys.path.insert(0, str(REPO_ROOT / "llm-matching" / "baselines"))
    import run_judge_opus55 as rj
    rj.configure(MODEL)
    rj.CACHE_PATH = JUDGE_CACHE_PATH
    return rj


def judge_candidates():
    """Top-10 Lean Finder cosine candidates per statement, each with its Lean
    statement text from Neo4j -- the input format of the six-project judge run."""
    import dotenv
    from neo4j import GraphDatabase
    dotenv.load_dotenv(REPO_ROOT / ".env")
    drv = GraphDatabase.driver(os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
    try:
        with drv.session(database=DB) as s:
            stmt = {(r["m"], r["n"]): r["s"] or r["c"] or "" for r in s.run(
                "MATCH (d:LeanDeclaration) RETURN d.module AS m, d.name AS n, d.statement AS s, d.content AS c")}
    finally:
        drv.close()
    z = load_npz(DB)
    cos = z["cos"].astype(np.float32)
    rows = []
    for i in range(cos.shape[0]):
        top = np.argsort(-cos[i])[:10]
        rows.append({"project": DB, "nl_id": str(z["nl_id"][i]), "nl_text": str(z["nl_text"][i]), "candidates": [
            {"position": p + 1, "fl_idx": int(j), "lean_name": str(z["lean_name"][j]), "cos": float(cos[i, j]),
             "statement": stmt.get((str(z["lean_module"][j]), str(z["lean_name"][j])), "")}
            for p, j in enumerate(top)]})
    return rows


def judge(concurrency):
    rj = _judge_runner()
    rows = judge_candidates()
    with open(JUDGE_ROWS_PATH, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cache = rj.load_cache()
    rj.run(rows, cache, concurrency)
    rj.usage_report(cache)


def score():
    z = load_npz(DB)
    nl_id, lean_name, nl_kind = z["nl_id"], z["lean_name"], z["nl_kind"]
    truth_all, subkind = neo4j_truth()
    truth_core = {(n, l) for n, l in truth_all if subkind.get(n, "") not in EXCLUDE_SUBKINDS}
    row_kind = {str(nl_id[i]): str(nl_kind[i]).lower() for i in range(len(nl_id))}

    def pairs(edges):
        return {(str(nl_id[i]), str(lean_name[j])) for i, j in edges}

    def core(p):
        return {(n, l) for n, l in p if row_kind.get(n, "") not in EXCLUDE_SUBKINDS}

    saved = json.loads(EDGES_PATH.read_text())
    hybrid = {(int(r.nl_row), int(r.lean_idx)) for r in pd.read_csv(ACCEPT_PATH).itertuples()}
    cache = json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {}
    n_judged = n_rows = 0
    for g in map(json.loads, open(GRAY_PATH, encoding="utf-8")):
        n_rows += 1
        entry = cache.get(f"{g['project']}|{g['nl_row']}", {})
        if entry.get("status") != "ok":
            continue
        n_judged += 1
        hybrid |= {(int(g["nl_row"]), int(c["lean_idx"]))
                   for c, v in zip(g["candidates"], entry["verdict"]["candidates"]) if v["verdict"] == "match"}

    methods = [("cosine", saved["cosine"]), ("deterministic", saved["deterministic"]), ("hybrid", hybrid)]
    if JUDGE_CACHE_PATH.exists() and JUDGE_ROWS_PATH.exists():
        jcache = json.loads(JUDGE_CACHE_PATH.read_text())
        row_index = {str(n): i for i, n in enumerate(nl_id)}
        judged = set()
        for r in map(json.loads, open(JUDGE_ROWS_PATH, encoding="utf-8")):
            entry = jcache.get(f"{r['project']}|{r['nl_id']}", {})
            if entry.get("status") == "ok":
                by_pos = {c["position"]: c["fl_idx"] for c in r["candidates"]}
                judged |= {(row_index[r["nl_id"]], by_pos[k]) for k in entry["formalizes"]}
        methods.append(("llm judge", judged))
    out = []
    for name, edges in methods:
        pred = core(pairs(edges))
        tp, fp, fn = len(pred & truth_core), len(pred - truth_core), len(truth_core - pred)
        p, r, f1, f2 = prf(tp, fp, fn)
        out.append(dict(model=name, tp=tp, fp=fp, fn=fn, precision=p, recall=r, f1=f1, f2=f2))
    df = pd.DataFrame(out)
    print(f"core truth: {len(truth_core)} edges (of {len(truth_all)}); settings {saved['settings']}")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"hybrid gray rows judged: {n_judged}/{n_rows}")
    df.to_csv(RESULTS_PATH, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "run", "judge", "score"])
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--band", type=float, nargs=2, metavar=("T_ACCEPT", "T_REJECT"), default=None,
                    help="fixed hybrid band instead of the all-six pick; all hybrid outputs get a _fixed_* suffix")
    ap.add_argument("--model", default="claude-opus-5-5", choices=["claude-opus-5-5", "claude-opus-5"],
                    help="LLM for the hybrid gray zone; another model gets its own cache and results file")
    ap.add_argument("--judge-run", type=int, default=1,
                    help="replicate number of the LLM-judge run; runs > 1 get their own cache (_run<N>)")
    args = ap.parse_args()
    global FIXED_BAND, EDGES_PATH, ACCEPT_PATH, GRAY_PATH, CACHE_PATH, RESULTS_PATH, MODEL, JUDGE_CACHE_PATH
    MODEL = args.model
    short = {"claude-opus-5-5": "opus55", "claude-opus-5": "opus5"}[args.model]
    JUDGE_CACHE_PATH = OUT / f"tao_judge_{short}{'' if args.judge_run == 1 else f'_run{args.judge_run}'}_cache.json"
    tag = ""
    if args.band:
        FIXED_BAND = tuple(args.band)
        tag = f"_fixed_{args.band[0]:.2f}_{args.band[1]:.2f}"
        EDGES_PATH = OUT / f"tao_edges{tag}.json"
        ACCEPT_PATH = OUT / f"tao_accept_tier{tag}.csv"
        GRAY_PATH = OUT / f"tao_gray_zone{tag}.jsonl"
    CACHE_PATH = OUT / f"tao_{short}_cache{tag}.json"
    RESULTS_PATH = OUT / f"tao_results{tag}{'' if short == 'opus55' else '_' + short}.csv"
    {"prepare": prepare, "run": lambda: run(args.concurrency), "judge": lambda: judge(args.concurrency),
     "score": score}[args.step]()


if __name__ == "__main__":
    main()
