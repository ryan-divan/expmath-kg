# -*- coding: utf-8 -*-
"""Bar charts of retrieval-stage cosine similarity for true (ground-truth) NL/FL
pairs found among the top-10 candidates, before LLM judging - one panel per
project, 6 projects (localic-caratheodory excluded per user instruction 2026-08-10),
matching the bins in the LaTeX table built alongside this script.

    python plot_true_pair_cosine_bins.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).resolve().parent / "data"
CANDIDATES_PATH = DATA_DIR / "candidates" / "candidates_ranked_cosine_all7proj_20260809.jsonl"
FIGURES_DIR = DATA_DIR / "figures"

PROJECTS = ["carleson", "ergodic-theory", "pfr", "brownian-motion", "flt", "sphere-eversion"]
BIN_EDGES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
BIN_LABELS = ["<0.5", "[0.5,0.6)", "[0.6,0.7)", "[0.7,0.8)", "[0.8,0.9)", "[0.9,1.0]"]


def bin_of(cos: float) -> int:
    if cos < 0.5:
        return 0
    for i in range(1, len(BIN_EDGES)):
        if BIN_EDGES[i - 1] <= cos < BIN_EDGES[i]:
            return i
    return len(BIN_LABELS) - 1


def load_counts() -> dict:
    rows = [json.loads(l) for l in open(CANDIDATES_PATH, "r", encoding="utf-8")]
    rows = [r for r in rows if r["project"] != "localic-caratheodory"]

    counts = {p: [0] * len(BIN_LABELS) for p in PROJECTS}
    for row in rows:
        true_set = set(row["true_fl_idx"])
        if not true_set:
            continue
        for c in row["candidates"]:
            if c["fl_idx"] in true_set and c.get("cos") is not None:
                counts[row["project"]][bin_of(c["cos"])] += 1
    return counts


def main():
    counts = load_counts()

    fig, axes = plt.subplots(2, 3, figsize=(9.5, 6.0), sharey=False)
    for ax, project in zip(axes.flat, PROJECTS):
        vals = counts[project]
        bars = ax.bar(range(len(BIN_LABELS)), vals, color="#4C72B0", edgecolor="black", linewidth=0.5)
        ax.set_title(project, fontsize=10)
        ax.set_xticks(range(len(BIN_LABELS)))
        ax.set_xticklabels(BIN_LABELS, rotation=45, ha="right", fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_ylabel("# true pairs", fontsize=8)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.annotate(str(v), (bar.get_x() + bar.get_width() / 2, v),
                            ha="center", va="bottom", fontsize=6.5)

    fig.suptitle("Retrieval-stage cosine similarity of true NL/FL pairs (before LLM judging)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out_path = FIGURES_DIR / f"true_pair_cosine_bins_6proj.{ext}"
        fig.savefig(out_path, dpi=200)
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
