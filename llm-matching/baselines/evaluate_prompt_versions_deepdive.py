# -*- coding: utf-8 -*-
"""Deeper-dive companion to `evaluate_prompt_versions.py`: adds the
per-project (carleson/ergodic-theory/pfr) breakdown that script doesn't
compute, and re-packages the bootstrap CIs / miss-mode detail / crosstabs it
already computes into one file scoped for the metric-deep-dive artifact
(see `data/summaries/prompt_version_deepdive_*.json`'s consumer,
prompt_version_deepdive.html).

Requires `evaluate_prompt_versions.py` to have already been run for the same
`--v2v3-run-date` (reads its verdict files directly; does not re-derive
anything it already computed correctly).

    python evaluate_prompt_versions_deepdive.py --v2v3-run-date 20260808
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "old-judge-run"))  # for evaluate_llm_blueprint
import evaluate_prompt_versions as epv  # noqa: E402
import evaluate_llm_blueprint as base  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"
SUMMARIES_DIR = DATA_DIR / "summaries"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1-run-date", default="20260806")
    parser.add_argument("--v2v3-run-date", required=True)
    args = parser.parse_args()
    run_dates = {"v1": args.v1_run_date, "v2": args.v2v3_run_date, "v3": args.v2v3_run_date}

    comparison_path = SUMMARIES_DIR / f"prompt_version_comparison_{epv.PROJECTS_LABEL}_{epv.MODEL_LABEL}.json"
    if not comparison_path.exists():
        raise FileNotFoundError(f"{comparison_path} missing - run evaluate_prompt_versions.py first")
    summary = json.load(open(comparison_path, encoding="utf-8"))

    combined = {}
    for version in epv.VERSIONS:
        for arm in epv.ARMS:
            key = f"{version}|{arm}"
            rows = epv.load_rows(epv.verdicts_path(version, arm, run_dates[version]))
            combined[key] = {
                "slot_level": summary[key]["slot_level"],
                "row_level": summary[key]["row_level"],
                "bootstrap_ci": summary[key]["bootstrap_ci"],
                "confidently_wrong_rate": summary[key]["confidently_wrong_rate"],
                "false_no_match_verdict_rate": summary[key]["false_no_match_verdict_rate"],
                "verdict_vs_truth_crosstab": summary[key]["verdict_vs_truth_crosstab"],
                "per_project": base.per_project(rows),
            }
    combined["pairwise_mcnemar_row_exact_match"] = summary["pairwise_mcnemar_row_exact_match"]

    out_path = SUMMARIES_DIR / f"prompt_version_deepdive_{epv.PROJECTS_LABEL}_{epv.MODEL_LABEL}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
