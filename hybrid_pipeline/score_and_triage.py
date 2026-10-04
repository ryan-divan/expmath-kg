"""
Stage 1 of the hybrid GBM-A + LLM triage pipeline (see README.md for the
full picture). No LLM call happens here -- this stage only needs the
already-trained GBM-A machinery in ../gbm_v2/.

For every project, scores every (NL, Lean) pair with that project's LOPO
fold model (same methodology as ../gbm_v2/hungarian_match_a.py and
recall_at_k_a.py -- scored by a model that never saw this project), takes
each NL row's top TOP_K candidates by calibrated probability, and sorts
each candidate into one of three tiers:

  - accept: prob >= T_ACCEPT  -> written directly to data/accept_tier.csv
    as a final prediction, no LLM needed.
  - reject: prob <= T_REJECT  -> dropped. Not written anywhere (would just
    be thousands of confidently-irrelevant rows); only counted.
  - gray:   everything between -> written to data/gray_zone_candidates.jsonl,
    grouped one row per NL statement (not one row per candidate pair) with
    all of that row's gray candidates together, so the eventual LLM call
    can judge them jointly in a single request -- the same per-statement
    framing already validated in ../../../llm-matching/PROMPT_llm_blueprint.md,
    and the reason a NL row with e.g. 4 gray candidates costs one call, not
    four.

Each gray-zone row also carries that same NL row's already_accepted nodes
(name + content, no score -- same as the gray candidates), so the prompt
can frame the task as "these nodes already formalize this statement,
completely or partially; judge whether any of the following also do" per
the 2026-08-09 prompt-design discussion, instead of judging gray
candidates blind to what's already been decided about their own row.

`is_true_local_match` / `true_local_match_count` are carried in the gray-
zone file for later scoring only, exactly like `true_fl_idx` in
llm-matching's candidate files -- they must never be rendered into the
prompt Stage 2 builds.

    python score_and_triage.py
"""
from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent / "scripts" / "blueprint_generation"))
import _pathsetup  # noqa: F401

import json

import numpy as np
import pandas as pd

import config
from dense_features_a import compute_dense_features
from hard_gates import gated_lean_mask, gated_nl_mask
from hungarian_match_a import score_dense_matrix, train_fold_model
from npz_io import PROJECTS, load_jsonl_df, load_npz


def top_k_sorted(prob_matrix, k):
    n_nl, n_lean = prob_matrix.shape
    k_eff = min(k, n_lean)
    idx = np.argpartition(-prob_matrix, kth=k_eff - 1, axis=1)[:, :k_eff]
    vals = np.take_along_axis(prob_matrix, idx, axis=1)
    order = np.argsort(-vals, axis=1)
    return np.take_along_axis(idx, order, axis=1), np.take_along_axis(vals, order, axis=1)


def lean_field(jdf, name, field):
    return str(jdf.loc[name, field]) if name in jdf.index and pd.notna(jdf.loc[name, field]) else ""


def triage_project(project, prob_matrix, truth, nl_text, nl_kind, lean_name, lean_kind, jdf,
                   t_accept=None, t_reject=None):
    # t_accept / t_reject default to config's band; nested_triage.py passes the
    # band each leave-one-project-out fold selected.
    t_accept = config.T_ACCEPT if t_accept is None else t_accept
    t_reject = config.T_REJECT if t_reject is None else t_reject
    # Hard gates (see shared/hard_gates.py, fixed a priori, no labels): Lean
    # columns of a kind that can never be a match (generated `ctor`s)
    # are dropped from the candidate pool BEFORE top-K, not just scored low --
    # so a real candidate can't get crowded out of the top TOP_K slots by one
    # of these (confirmed happening in the sphere-eversion smoke test: several
    # false-accepted gray candidates were exactly this class of node). NL rows
    # whose kind is never formalized (remark/example/*-intro) are skipped
    # entirely -- no accept/reject/gray outcome, since there is nothing to
    # triage.
    lean_gate = gated_lean_mask(lean_name, lean_kind)
    nl_gate = gated_nl_mask(nl_kind)
    real_cols = np.flatnonzero(~lean_gate)
    top_idx_reduced, top_val = top_k_sorted(prob_matrix[:, real_cols], config.TOP_K)
    top_idx = real_cols[top_idx_reduced]
    n_nl = prob_matrix.shape[0]

    accept_rows, gray_rows = [], []
    counts = {"n_accept": 0, "n_reject": 0, "n_gray": 0, "accept_tp": 0, "accept_fp": 0, "n_gated_nl_rows": 0}

    for i in range(n_nl):
        if nl_gate[i]:
            counts["n_gated_nl_rows"] += 1
            continue
        true_set = {int(j) for j in truth[i]}
        row_gray, row_accepted = [], []
        for rank, (j, p) in enumerate(zip(top_idx[i].tolist(), top_val[i].tolist()), start=1):
            is_true = j in true_set
            name = str(lean_name[j])
            if p >= t_accept:
                counts["n_accept"] += 1
                counts["accept_tp" if is_true else "accept_fp"] += 1
                entry = {
                    "lean_idx": j, "lean_name": name, "lean_kind": str(lean_kind[j]),
                    "type_full": lean_field(jdf, name, "typeFull"),
                    "doc_string": lean_field(jdf, name, "docString"),
                    "a_score": p, "rank": rank,
                    "is_true_local_match": is_true,
                }
                accept_rows.append({"project": project, "nl_row": i, **entry})
                row_accepted.append(entry)
            elif p <= t_reject:
                counts["n_reject"] += 1
            else:
                counts["n_gray"] += 1
                row_gray.append({
                    "lean_idx": j, "lean_name": name, "lean_kind": str(lean_kind[j]),
                    "type_full": lean_field(jdf, name, "typeFull"),
                    "doc_string": lean_field(jdf, name, "docString"),
                    "a_score": p, "rank": rank,
                    "is_true_local_match": is_true,
                })
        if row_gray:
            gray_rows.append({
                "project": project, "nl_row": i,
                "nl_text": str(nl_text[i]), "nl_kind": str(nl_kind[i]),
                "true_local_match_count": len(true_set),
                "already_accepted": row_accepted,
                "candidates": row_gray,
            })

    counts["project"] = project
    counts["n_nl"] = n_nl
    counts["n_true_edges"] = sum(len(m) for m in truth)
    counts["accept_precision"] = (
        counts["accept_tp"] / counts["n_accept"] if counts["n_accept"] else float("nan")
    )
    counts["gray_calls_per_nl_row"] = len(gray_rows) / n_nl
    return accept_rows, gray_rows, counts


def main():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    base_df = pd.read_csv(config.CATEGORY_A_CSV)

    all_accept, all_gray, all_counts = [], [], []
    for project in PROJECTS:
        print(f"scoring {project} ...")
        model, calibrator, feature_cols = train_fold_model(base_df, project)
        features, dense_cols, lean_name = compute_dense_features(project)
        assert dense_cols == feature_cols, (dense_cols, feature_cols)
        prob_matrix = score_dense_matrix(model, calibrator, feature_cols, features)

        d = load_npz(project)
        jdf = load_jsonl_df(project)
        accept_rows, gray_rows, counts = triage_project(
            project, prob_matrix, d["truth"], d["nl_text"], d["nl_kind"], lean_name, d["lean_kind"], jdf,
        )
        all_accept.extend(accept_rows)
        all_gray.extend(gray_rows)
        all_counts.append(counts)
        print(f"  n_nl={counts['n_nl']:5d} true_edges={counts['n_true_edges']:4d}  "
              f"accept={counts['n_accept']:4d} (P={counts['accept_precision']:.4f})  "
              f"reject={counts['n_reject']:6d}  gray={counts['n_gray']:5d} "
              f"({len(gray_rows)} rows, {counts['gray_calls_per_nl_row']:.3f} calls/nl_row)  "
              f"gated_nl_rows={counts['n_gated_nl_rows']}")

    accept_df = pd.DataFrame(all_accept)
    accept_df.to_csv(config.DATA_DIR / "accept_tier.csv", index=False)

    with open(config.DATA_DIR / "gray_zone_candidates.jsonl", "w", encoding="utf-8") as f:
        for row in all_gray:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts_df = pd.DataFrame(all_counts)
    counts_df.to_csv(config.DATA_DIR / "triage_summary.csv", index=False)

    totals = counts_df[
        ["n_accept", "n_reject", "n_gray", "accept_tp", "accept_fp", "n_true_edges", "n_nl", "n_gated_nl_rows"]
    ].sum()
    print(f"\nTOTAL  accept={totals['n_accept']} (P={totals['accept_tp'] / totals['n_accept']:.4f})  "
          f"reject={totals['n_reject']}  gray={totals['n_gray']} ({len(all_gray)} nl_rows, "
          f"{len(all_gray) / totals['n_nl']:.3f} calls/nl_row)  "
          f"true_edges={totals['n_true_edges']}  gated_nl_rows={totals['n_gated_nl_rows']}")
    print(f"wrote {len(accept_df)} accept-tier rows -> {config.DATA_DIR / 'accept_tier.csv'}")
    print(f"wrote {len(all_gray)} gray-zone nl_rows ({totals['n_gray']} candidate slots) -> "
          f"{config.DATA_DIR / 'gray_zone_candidates.jsonl'}")


if __name__ == "__main__":
    main()
