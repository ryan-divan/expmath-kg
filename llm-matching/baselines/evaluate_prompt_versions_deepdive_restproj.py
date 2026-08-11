# -*- coding: utf-8 -*-
"""Deeper-dive companion to `evaluate_prompt_versions_restproj.py`: adds the
per-project (sphere-eversion/flt/brownian-motion) breakdown that script
doesn't compute, and repackages its bootstrap CIs / miss-mode detail /
crosstabs into one file scoped for the metric-deep-dive artifact - same
shape as `prompt_version_deepdive_carleson-ergodictheory-pfr_gemini-3.1-pro-preview.json`,
so both can feed the same artifact template.

Requires `evaluate_prompt_versions_restproj.py` to have already been run for
the same `--run-date` (reads its verdict files directly; does not re-derive
anything it already computed correctly).

    python evaluate_prompt_versions_deepdive_restproj.py --run-date 20260810
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import evaluate_prompt_versions_restproj as epv
import evaluate_llm_blueprint as base  # noqa: E402  (path already set up by epv's own imports)

DATA_DIR = Path(__file__).resolve().parent / "data"
SUMMARIES_DIR = DATA_DIR / "summaries"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-date", default="20260810")
    args = parser.parse_args()
    run_dates = {"v1": args.run_date, "v2": args.run_date, "v3": args.run_date}

    comparison_path = SUMMARIES_DIR / f"prompt_version_comparison_{epv.PROJECTS_LABEL}_{epv.MODEL_LABEL}.json"
    if not comparison_path.exists():
        raise FileNotFoundError(f"{comparison_path} missing - run evaluate_prompt_versions_restproj.py first")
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
