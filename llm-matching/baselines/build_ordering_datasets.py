"""Builds the three input datasets for the candidate-ordering ablation
(llm-matching/baselines/): does disclosing retrieval order and/or
cosine similarity to the matcher LLM change its verdicts? All three reuse
the same underlying top-10 cosine candidates from
`llm-matching/data/llm_blueprint_candidates_all7proj_20260806.jsonl` (see
`../collect_llm_blueprint_candidates.py`) - only what's exposed about their
order/score differs, which is what this ablation is testing. The three
paired version-1 prompts (prompts/PROMPT_llm_blueprint_{random,ranked,ranked_cosine}.md)
hold the match/no-match criteria fixed (identical to the
2026-08-06-patched `../PROMPT_llm_blueprint.md`) and vary only the
order/score-disclosure language, so that's the only manipulated variable
between arms. (Versions 2 and 3 in `prompts/` reuse these same three
datasets with different match-criteria wordings - see the README's
"Prompts" section.)

Scoped to carleson, ergodic-theory, and pfr only by default, per user
instruction 2026-08-06 (narrowed from the earlier all-projects-but-one draft
that excluded only localic-caratheodory) - 1,000 rows total (180 + 602 + 218).
Pass --scope all7proj to instead build the same three datasets across all
7 projects in the source file (1,989 rows), per user instruction 2026-08-09.

Every candidate keeps a `retrieval_rank` field (1 = highest cosine, always
the ORIGINAL rank, never shuffled) alongside `position` (the slot number
actually shown to the LLM - what `[N]` refers to in the per-call template,
and what a verdict's `position` is keyed back to). For the two ranked
datasets these are identical (rank order IS shown order); for
candidates_random.jsonl they differ. Anything scoring these results MUST
use `retrieval_rank`, not `position`, wherever it needs "was this the
top-cosine candidate" - e.g. evaluate_llm_blueprint.py's
baseline_top1_cosine() currently assumes position 1 == top cosine, which
breaks on the random dataset without this fix.

candidates_ranked.jsonl and candidates_ranked_cosine.jsonl are intentionally
byte-for-byte identical in candidate order/content - the difference between
the "ranked" and "ranked_cosine" arms lives entirely in which prompt's
per-call template renders the `cos` field into the text sent to the LLM,
not in the data. They're still written as two separate files so each arm's
call script points at its own input without needing to know the other arm's
convention.

    python build_ordering_datasets.py
    python build_ordering_datasets.py --scope all7proj --run-date 20260809
"""
import argparse
import json
import random
from pathlib import Path

SOURCE_PATH = Path(__file__).resolve().parent.parent / "old-judge-run" / "data" / "llm_blueprint_candidates_all7proj_20260806.jsonl"
OUT_DIR = Path(__file__).resolve().parent / "data" / "candidates"

SHUFFLE_SEED = 20260806  # fixed - deterministic across reruns, not tied to system time/PID

SCOPES = {
    "3proj": {"include_projects": {"carleson", "ergodic-theory", "pfr"},
              "label": "carleson-ergodictheory-pfr", "default_run_date": "20260806"},
    "all7proj": {"include_projects": None,  # None = every project in SOURCE_PATH
                 "label": "all7proj", "default_run_date": "20260809"},
    "restproj": {"include_projects": {"sphere-eversion", "flt", "brownian-motion"},
                 # the 3 of the remaining 4 non-3proj projects that aren't excluded
                 # (localic-caratheodory stays excluded, per the 2026-08-06 all7proj
                 # narrowing decision - see README/all7proj note above) - per user
                 # instruction 2026-08-10.
                 "label": "sphereeversion-flt-brownianmotion", "default_run_date": "20260810"},
}


def load_filtered_rows(include_projects: set | None) -> list[dict]:
    rows = []
    with open(SOURCE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if include_projects is None or row["project"] in include_projects:
                rows.append(row)
    return rows


def with_retrieval_rank(candidates: list[dict]) -> list[dict]:
    return [{**c, "retrieval_rank": c["position"]} for c in candidates]


def build_ranked(rows: list[dict]) -> list[dict]:
    return [{**row, "candidates": with_retrieval_rank(row["candidates"])} for row in rows]


def build_random(rows: list[dict], seed: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for row in rows:
        shuffled = with_retrieval_rank(row["candidates"])
        rng.shuffle(shuffled)
        for new_pos, c in enumerate(shuffled, start=1):
            c["position"] = new_pos
        out.append({**row, "candidates": shuffled})
    return out


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=list(SCOPES), default="3proj")
    parser.add_argument("--run-date", default=None, help="defaults to the scope's default_run_date")
    args = parser.parse_args()

    scope = SCOPES[args.scope]
    include_projects = scope["include_projects"]
    projects_label = scope["label"]
    run_date = args.run_date or scope["default_run_date"]

    rows = load_filtered_rows(include_projects)
    per_project = {}
    for row in rows:
        per_project[row["project"]] = per_project.get(row["project"], 0) + 1
    print(f"loaded {len(rows)} rows from {include_projects or 'all projects'}: {per_project}")

    ranked = build_ranked(rows)
    write_jsonl(ranked, OUT_DIR / f"candidates_ranked_{projects_label}_{run_date}.jsonl")
    write_jsonl(ranked, OUT_DIR / f"candidates_ranked_cosine_{projects_label}_{run_date}.jsonl")

    randomized = build_random(rows, SHUFFLE_SEED)
    write_jsonl(randomized, OUT_DIR / f"candidates_random_{projects_label}_{run_date}.jsonl")

    print(f"wrote {len(ranked)} rows each to candidates_ranked_{projects_label}_{run_date}.jsonl, "
          f"candidates_ranked_cosine_{projects_label}_{run_date}.jsonl, "
          f"candidates_random_{projects_label}_{run_date}.jsonl in {OUT_DIR}")


if __name__ == "__main__":
    main()
