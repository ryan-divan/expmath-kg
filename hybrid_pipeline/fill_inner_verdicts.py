r"""Judge the training-side candidates that relative_band_eval.py had no verdict for.

For every outer fold P and training project Q, the inner GBM-A (trained
without {P, Q}) puts some top-10 candidates in the widest gray zone
(0.05, 0.90) that no cached Opus 5.5 run has judged. One call per
(project, statement) covers all of that statement's unjudged candidates, with
the same prompt/model/settings as run_nested_opus55.py and the statement's
>= 0.90 accept tier (ordinary LOPO scores) as already-accepted context -- the
same context the fixed (0.90, 0.05) run used. Verdicts are keyed by
(project, nl_row, lean_idx), so relative_band_eval.py picks them up.

    .venv/bin/python hybrid_pipeline/fill_inner_verdicts.py --dry-run
    .venv/bin/python hybrid_pipeline/fill_inner_verdicts.py
    .venv/bin/python hybrid_pipeline/fill_inner_verdicts.py --model claude-opus-5   # same rows, another model
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "blueprint_generation"))
sys.path.insert(0, str(REPO / "hybrid_pipeline"))
import _pathsetup  # noqa: E402,F401

import run_nested_opus55 as r55  # noqa: E402
from nested_lopo import NestedLOPO  # noqa: E402
from nested_triage import top_k  # noqa: E402
from npz_io import load_jsonl_df, load_npz  # noqa: E402
from relative_band_eval import DATA, load_verdicts  # noqa: E402
from score_and_triage import lean_field  # noqa: E402

ROWS_PATH = DATA / "inner_fill_gray_zone.jsonl"
CACHE_PATH = DATA / "inner_fill_opus55_cache.json"
LOW, HIGH = 0.05, 0.90


def judge_existing_rows(model):
    """Judge the already-built fill rows with another model, into its own cache.
    The rows are the inner gray-zone candidates outside the (0.90, 0.05) gray
    zone, so they are the same gap for any model judged on that zone."""
    r55.configure(model)
    short = r55.MODELS[model][0]
    r55.CACHE_PATH = DATA / f"inner_fill_{short}_cache.json"
    rows = [json.loads(line) for line in open(ROWS_PATH, encoding="utf-8")]
    cache = r55.load_cache()
    r55.run(rows, cache, 8)
    r55.usage_report(cache)


def main():
    if "--model" in sys.argv:
        model = sys.argv[sys.argv.index("--model") + 1]
        if model != "claude-opus-5-5":
            judge_existing_rows(model)
            return
    verdicts = load_verdicts([(DATA / "nested_triage_gray_zone_fixed_0.90_0.05.jsonl", DATA / "nested_opus55_cache_fixed_0.90_0.05.json"),
                              (DATA / "nested_triage_gray_zone.jsonl", DATA / "nested_opus55_cache.json")])
    eng = NestedLOPO(verbose=False)
    missing = collections.defaultdict(dict)  # (q, i) -> {j: best inner score}
    for p in eng.projects:
        for q in eng.projects:
            if q == p:
                continue
            m = eng.meta[q]
            idx, vals = top_k(eng.a_scores(q, frozenset({p, q})), m["lean_gate"], 10)
            for i in np.flatnonzero(~m["nl_gate"]):
                for j, s in zip(idx[i].tolist(), vals[i].tolist()):
                    if LOW < s < HIGH and (q, int(i), j) not in verdicts:
                        missing[(q, int(i))][j] = max(s, missing[(q, int(i))].get(j, 0.0))

    rows = []
    for q in eng.projects:
        keys = sorted(i for (qq, i) in missing if qq == q)
        if not keys:
            continue
        d, jdf = load_npz(q), load_jsonl_df(q)
        idx, vals = top_k(eng.a_scores(q, frozenset({q})), eng.meta[q]["lean_gate"], 10)

        def entry(j, s):
            name = str(d["lean_name"][j])
            return {"lean_idx": int(j), "lean_name": name, "lean_kind": str(d["lean_kind"][j]),
                    "type_full": lean_field(jdf, name, "typeFull"), "doc_string": lean_field(jdf, name, "docString"),
                    "a_score": float(s), "is_true_local_match": int(j) in {int(t) for t in d["truth"][i]}}

        for i in keys:
            cands = sorted(missing[(q, i)].items(), key=lambda kv: -kv[1])
            accepted = [entry(j, s) for j, s in zip(idx[i].tolist(), vals[i].tolist()) if s >= HIGH]
            rows.append({"project": q, "nl_row": i, "nl_text": str(d["nl_text"][i]), "nl_kind": str(d["nl_kind"][i]),
                         "already_accepted": accepted, "candidates": [entry(j, s) for j, s in cands]})

    n_cand = sum(len(r["candidates"]) for r in rows)
    print(f"{len(rows)} statements, {n_cand} unjudged candidates "
          f"(~${len(rows) * 30.96 / 1376:.0f} at the fixed-band run's cost per call)")
    with open(ROWS_PATH, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if "--dry-run" in sys.argv:
        return
    r55.CACHE_PATH = CACHE_PATH
    cache = r55.load_cache()
    r55.run(rows, cache, 8)
    r55.usage_report(cache)


if __name__ == "__main__":
    main()
