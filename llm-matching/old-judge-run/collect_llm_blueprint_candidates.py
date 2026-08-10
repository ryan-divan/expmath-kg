"""Non-LLM retrieval step for the LLM-blueprint judge: for every NL statement
in each of the 7 projects, take its top-10 FL candidates by raw cosine
similarity (matching/data/<project>.npz's `cos` matrix - plain cosine, not
matcher.py's RRF/softmax candidate selection) and collect everything the
downstream LLM-call script and the eventual (non-LLM) ground-truth comparison
both need, into one combined JSONL file.

Lives under matching-trials/llm/ (a self-contained trial, per this repo's
matching-trials/hungarian convention) but reads its NL/FL cosine data
straight from the main matching/data/ pipeline rather than duplicating those
npz files - this trial isn't a different data snapshot, just a different
judging method layered on the same candidates.

Statement text: primary source is Neo4j's FormalLanguageEntity.statement
(fl_statement_pull.py's fl_statements_all7proj_20260806.pkl - elaborator-derived, already
signature-only, ~93-100% coverage across all 7 projects including the 2 with
no local checkout). Falls back to lean_source.py's local-.lean-file regex
scan only when Neo4j's statement is null, to squeeze out the last bit of
coverage for the 5 projects that have a local checkout.

Deliberately NOT the LLM call itself - this only prepares the data.

    python collect_llm_blueprint_candidates.py
"""
import json
import pickle
from pathlib import Path

import numpy as np

import lean_source

MATCHING_DATA_DIR = Path(__file__).resolve().parents[3] / "matching" / "data"
DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_PATH = DATA_DIR / "llm_blueprint_candidates_all7proj_20260806.jsonl"
STATEMENTS_PATH = DATA_DIR / "fl_statements_all7proj_20260806.pkl"

PROJECTS = [
    "brownian-motion",
    "carleson",
    "ergodic-theory",
    "flt",
    "localic-caratheodory",
    "pfr",
    "sphere-eversion",
]

TOP_K = 10


def get_statement(neo4j_statements, project, module, name):
    rec = neo4j_statements.get((module, name))
    if rec is not None and rec.get("statement"):
        return rec["statement"], "neo4j"
    local = lean_source.fl_statement_signature(project, module, name)
    if local is not None:
        return local, "local_regex"
    return None, None


def collect_project(project, neo4j_statements):
    d = np.load(MATCHING_DATA_DIR / f"{project}.npz", allow_pickle=True)
    cos, truth = d["cos"], d["truth"]
    lean_name, lean_module, lean_kind = d["lean_name"], d["lean_module"], d["lean_kind"]
    nl_id, nl_title, nl_text, nl_kind = d["nl_id"], d["nl_title"], d["nl_text"], d["nl_kind"]

    n_nl, n_fl = cos.shape
    k = min(TOP_K, n_fl)
    rows = []
    for i in range(n_nl):
        top_idx = np.argsort(-cos[i])[:k]
        candidates = []
        for rank, j in enumerate(top_idx.tolist()):
            module, name = str(lean_module[j]), str(lean_name[j])
            statement, source = get_statement(neo4j_statements, project, module, name)
            candidates.append({
                "position": rank + 1,
                "fl_idx": int(j),
                "lean_name": name,
                "lean_module": module,
                "lean_kind": str(lean_kind[j]),
                "cos": float(cos[i, j]),
                "statement": statement,
                "statement_source": source,
            })
        rows.append({
            "project": project,
            "nl_id": str(nl_id[i]),
            "nl_kind": str(nl_kind[i]),
            "nl_title": str(nl_title[i]),
            "nl_text": str(nl_text[i]),
            "true_fl_idx": sorted(int(t) for t in truth[i]),
            "candidates": candidates,
        })
    return rows


def main():
    with open(STATEMENTS_PATH, "rb") as f:
        all_neo4j_statements = pickle.load(f)

    all_rows = []
    for project in PROJECTS:
        rows = collect_project(project, all_neo4j_statements.get(project, {}))
        n_with_gt = sum(1 for r in rows if r["true_fl_idx"])
        n_gt_outside_top10 = sum(
            1 for r in rows
            if r["true_fl_idx"] and not (set(r["true_fl_idx"]) & {c["fl_idx"] for c in r["candidates"]})
        )
        candidates = [c for r in rows for c in r["candidates"]]
        n_neo4j = sum(1 for c in candidates if c["statement_source"] == "neo4j")
        n_local = sum(1 for c in candidates if c["statement_source"] == "local_regex")
        n_missing = sum(1 for c in candidates if c["statement"] is None)
        lengths = [len(c["statement"]) for c in candidates if c["statement"] is not None]
        avg_len = sum(lengths) / len(lengths) if lengths else 0
        print(f"{project}: {len(rows)} NL rows, {n_with_gt} with ground truth, "
              f"{n_gt_outside_top10} where every true FL falls outside the top-{TOP_K} | "
              f"statement text: {n_neo4j} neo4j + {n_local} local_regex + {n_missing} missing "
              f"= {len(candidates)} (avg {avg_len:.0f} chars, max {max(lengths) if lengths else 0})")
        all_rows.extend(rows)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(all_rows)} rows to {OUT_PATH}")


if __name__ == "__main__":
    main()
