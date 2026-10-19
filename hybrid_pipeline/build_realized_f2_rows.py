r"""Prompt rows and accept tier for the per-fold realized-F2 bands, for a fresh
LLM run (run_nested_opus55.py --tag _realized_f2).

Bands are the absolute-grid, tolerance-0 picks of relative_band_eval.py
(band_counts.BANDS). Built with score_and_triage.triage_project on each
project's ordinary LOPO scores -- the same construction nested_triage.py uses.

    .venv/bin/python hybrid_pipeline/build_realized_f2_rows.py
    .venv/bin/python hybrid_pipeline/build_realized_f2_rows.py --model claude-opus-5   # -> tag _realized_f2_opus5
"""
from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "blueprint_generation"))
sys.path.insert(0, str(REPO / "hybrid_pipeline"))
import _pathsetup  # noqa: E402,F401

import config  # noqa: E402
from band_counts import BANDS  # noqa: E402
from nested_lopo import NestedLOPO  # noqa: E402
from npz_io import load_jsonl_df, load_npz  # noqa: E402
from score_and_triage import triage_project  # noqa: E402

TAG = "_realized_f2"


def main():
    bands, tag = BANDS, TAG
    if "--model" in sys.argv:
        # bands selected with this model's own verdicts (relative_band_eval.py --tol 0 --model ...)
        short = {"claude-opus-5-5": "opus55", "claude-opus-5": "opus5"}[sys.argv[sys.argv.index("--model") + 1]]
        sel = json.loads((config.DATA_DIR / f"realized_f2_bands_{short}_tol0.json").read_text())
        bands = {p: tuple(v) for p, v in sel["absolute"]["per_fold"].items()}
        tag = f"{TAG}_{short}"
    print(f"bands: {bands} -> tag {tag}")
    eng = NestedLOPO(verbose=False)
    accept_out, prompt_rows = [], []
    for p, (ta, tr) in bands.items():
        d = load_npz(p)
        acc, gray, _ = triage_project(p, eng.a_scores(p, frozenset({p})), d["truth"], d["nl_text"], d["nl_kind"],
                                      d["lean_name"], d["lean_kind"], load_jsonl_df(p), t_accept=ta, t_reject=tr)
        accept_out += acc
        prompt_rows += [{**g, "t_accept": ta, "t_reject": tr} for g in gray]
    pd.DataFrame(accept_out).to_csv(config.DATA_DIR / f"nested_accept_tier{tag}.csv", index=False)
    with open(config.DATA_DIR / f"nested_triage_gray_zone{tag}.jsonl", "w", encoding="utf-8") as f:
        for g in prompt_rows:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(f"{len(accept_out)} accept-tier edges, {len(prompt_rows)} prompt rows, "
          f"{sum(len(g['candidates']) for g in prompt_rows)} gray candidates")


if __name__ == "__main__":
    main()
