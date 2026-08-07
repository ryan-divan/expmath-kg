"""Builds the three input datasets for the candidate-ordering ablation
(llm-matching/ordering-ablation/): does disclosing retrieval order and/or
cosine similarity to the matcher LLM change its verdicts? All three reuse
the same underlying top-10 cosine candidates from
`llm-matching/data/llm_blueprint_candidates.jsonl` (see
`../collect_llm_blueprint_candidates.py`) - only what's exposed about their
order/score differs, which is what this ablation is testing. The three
paired prompts (PROMPT_llm_blueprint_{random,ranked,ranked_cosine}.md) hold
the match/no-match criteria fixed (identical to the 2026-08-06-patched
`../PROMPT_llm_blueprint.md`) and vary only the order/score-disclosure
language, so that's the only manipulated variable between arms.

Scoped to carleson, ergodic-theory, and pfr only, per user instruction
2026-08-06 (narrowed from the earlier all-projects-but-one draft that
excluded only localic-caratheodory) - 1,000 rows total (180 + 602 + 218).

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
"""
import json
import random
from pathlib import Path

SOURCE_PATH = Path(__file__).resolve().parent.parent / "data" / "llm_blueprint_candidates.jsonl"
OUT_DIR = Path(__file__).resolve().parent / "data"

INCLUDE_PROJECTS = {"carleson", "ergodic-theory", "pfr"}
SHUFFLE_SEED = 20260806  # fixed - deterministic across reruns, not tied to system time/PID


def load_filtered_rows() -> list[dict]:
    rows = []
    with open(SOURCE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["project"] in INCLUDE_PROJECTS:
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
    rows = load_filtered_rows()
    per_project = {}
    for row in rows:
        per_project[row["project"]] = per_project.get(row["project"], 0) + 1
    print(f"loaded {len(rows)} rows from {INCLUDE_PROJECTS}: {per_project}")

    ranked = build_ranked(rows)
    write_jsonl(ranked, OUT_DIR / "candidates_ranked.jsonl")
    write_jsonl(ranked, OUT_DIR / "candidates_ranked_cosine.jsonl")

    randomized = build_random(rows, SHUFFLE_SEED)
    write_jsonl(randomized, OUT_DIR / "candidates_random.jsonl")

    print(f"wrote {len(ranked)} rows each to candidates_ranked.jsonl, "
          f"candidates_ranked_cosine.jsonl, candidates_random.jsonl in {OUT_DIR}")


if __name__ == "__main__":
    main()
