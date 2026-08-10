# -*- coding: utf-8 -*-
"""Reshapes prompt version 3's raw per-row responses
(`{"verdicts": [{"id", "verdict", "reason"}], "formalizes": [ids]}` - see
`prompts/PROMPT_v3_*.md`) into the row shape `../evaluate_llm_blueprint.py`
expects: one row per NL statement with
project/nl_id/nl_text/true_fl_idx/candidates/verdict, verdict being
`{overall_verdict, missing_content_note, candidates: [{position, verdict,
justification}]}`.

Version 3 has no `overall_verdict`/complete-vs-partial concept of its own -
only a per-candidate formalizes/not verdict and a flat `formalizes` id
list. `reshape_verdict()` derives `overall_verdict` from the count of
"formalizes" candidates, mirroring how versions 1/2 define the same three
buckets (see `../PROMPT_llm_blueprint.md`'s TASK section):
    0 matches  -> "no_match"
    1 match    -> "complete"
    2+ matches -> "partial" (`missing_content_note` stays null - version 3
                  never says what's missing, only which candidates
                  formalize the statement, so there is nothing to put
                  there)

Expects one raw-output file per arm at
`data/v3_output/predictions_{arm}[_patched].jsonl`, one JSON object per
line in the SAME row shape `call_opus5_max.py`'s `call_one()` writes:
`{id, project, nl_id, true_fl_idx, verdict, usage, stop_reason, error}` -
where `verdict` here is version 3's own `{"verdicts": [...], "formalizes":
[...]}` object (already JSON-parsed). No version-3 call script exists yet
(see `README.md`'s "Prompts" section) - whichever one gets written should
follow this same row convention so this script needs no changes once real
output exists.

    python build_verdicts_from_v3.py --run-date 20260810 --model-label claude-opus-5-max
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
CANDIDATES_DIR = DATA_DIR / "candidates"
VERDICTS_DIR = DATA_DIR / "verdicts"
INPUT_DIR = DATA_DIR / "v3_output"

PROJECTS_LABEL = "carleson-ergodictheory-pfr"
ARMS = ["random", "ranked", "ranked_cosine"]
DATASET_FILES = {
    "random": f"candidates_random_{PROJECTS_LABEL}_20260806.jsonl",
    "ranked": f"candidates_ranked_{PROJECTS_LABEL}_20260806.jsonl",
    "ranked_cosine": f"candidates_ranked_cosine_{PROJECTS_LABEL}_20260806.jsonl",
}


def reshape_verdict(v3_verdict: dict, n_candidates: int) -> dict:
    """version 3's {"verdicts": [{"id","verdict","reason"}], "formalizes": [ids]}
    -> versions 1/2's {"overall_verdict", "missing_content_note", "candidates": [...]}.

    `id` is expected to run 1..n_candidates, matching the `[N]` bracket number
    each version-3 arm's per-call template shows (see prompts/PROMPT_v3_*.md) -
    a structural violation here means the model didn't follow instructions,
    not a genuine edge case, so this raises rather than guessing.
    """
    by_id = {v["id"]: v for v in v3_verdict["verdicts"]}
    expected_ids = set(range(1, n_candidates + 1))
    if set(by_id) != expected_ids:
        raise ValueError(f"expected ids {sorted(expected_ids)}, got {sorted(by_id)}")

    matches = set(v3_verdict["formalizes"])
    if not matches <= expected_ids:
        raise ValueError(f"formalizes contains id(s) outside {sorted(expected_ids)}: {sorted(matches)}")
    # formalizes must exactly agree with the per-candidate verdicts - it's meant to be a
    # redundant summary of them, not an independent claim (see prompts/PROMPT_v3_*.md).
    verdict_matches = {cid for cid, v in by_id.items() if v["verdict"] == "formalizes"}
    if matches != verdict_matches:
        raise ValueError(
            f"formalizes {sorted(matches)} disagrees with per-candidate verdicts {sorted(verdict_matches)}"
        )

    candidates = []
    for cid in range(1, n_candidates + 1):
        is_match = cid in matches
        candidates.append({
            "position": cid,
            "verdict": "match" if is_match else "no_match",
            "justification": by_id[cid].get("reason") if is_match else None,
        })

    n_match = len(matches)
    if n_match == 0:
        overall = "no_match"
    elif n_match == 1:
        overall = "complete"
    else:
        overall = "partial"
    return {"overall_verdict": overall, "missing_content_note": None, "candidates": candidates}


def load_rows_by_key(dataset_file: str) -> dict[tuple[str, str], dict]:
    rows = {}
    with open(CANDIDATES_DIR / dataset_file, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows[(row["project"], row["nl_id"])] = row
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-date", required=True, help='e.g. "20260810" - when this v3 call actually ran')
    parser.add_argument("--model-label", required=True,
                         help='e.g. "claude-opus-5-max" - matches the _{projects}_{date}_{model} '
                              'labeling convention in ../README.md')
    args = parser.parse_args()

    for arm in ARMS:
        rows_by_key = load_rows_by_key(DATASET_FILES[arm])
        patched_path = INPUT_DIR / f"predictions_{arm}_patched.jsonl"
        pred_path = patched_path if patched_path.exists() else INPUT_DIR / f"predictions_{arm}.jsonl"
        if not pred_path.exists():
            raise FileNotFoundError(
                f"{pred_path} missing - run the version-3 call script for arm={arm} first"
            )

        out_rows = []
        for line in open(pred_path, "r", encoding="utf-8"):
            pred = json.loads(line)
            if pred["error"]:
                raise RuntimeError(f"{arm}: row {pred['id']} still failed ({pred['error']}) - retry it first")

            row = rows_by_key[(pred["project"], pred["nl_id"])]
            verdict = reshape_verdict(pred["verdict"], len(row["candidates"]))

            out_rows.append({
                "project": row["project"],
                "nl_id": row["nl_id"],
                "nl_text": row["nl_text"],
                "true_fl_idx": row["true_fl_idx"],
                "candidates": row["candidates"],
                "verdict": verdict,
            })

        out_path = VERDICTS_DIR / f"llm_blueprint_verdicts_{arm}_{PROJECTS_LABEL}_{args.run_date}_{args.model_label}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{arm}: wrote {len(out_rows)} rows to {out_path} (source: {pred_path.name})")


if __name__ == "__main__":
    main()
