# -*- coding: utf-8 -*-
"""Single grouped bar chart of retrieval-stage cosine similarity for true (ground-truth)
NL/FL pairs found among the top-10 candidates, before LLM judging - 6 projects
(localic-caratheodory excluded) plus an aggregate "Total" series, one color each,
grouped per cosine bin. Y-axis is normalized to percent-of-series-total (not raw
counts) so projects with very different pair counts (e.g. ergodic-theory's 650 vs.
sphere-eversion's 67) are shape-comparable. Companion to plot_true_pair_cosine_bins.py
(the 2x3 per-project panel version) - same bins, same underlying data.

    python plot_true_pair_cosine_bins_grouped.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"
CANDIDATES_PATH = DATA_DIR / "candidates" / "candidates_ranked_cosine_all7proj_20260809.jsonl"
FIGURES_DIR = DATA_DIR / "figures"

PROJECTS = ["carleson", "ergodic-theory", "pfr", "brownian-motion", "flt", "sphere-eversion"]
BIN_EDGES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
BIN_LABELS = ["<0.5", "0.5-0.6", "0.6-0.7", "0.7-0.8", "0.8-0.9", "0.9-1.0"]

COLORS = {
    "carleson": "#4C72B0", "ergodic-theory": "#DD8452", "pfr": "#55A868",
    "brownian-motion": "#C44E52", "flt": "#8172B2", "sphere-eversion": "#937860",
    "Total": "#333333",
}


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

    counts["Total"] = [sum(counts[p][i] for p in PROJECTS) for i in range(len(BIN_LABELS))]
    return counts


def main():
    counts = load_counts()
    series_names = PROJECTS + ["Total"]
    pct = {}
    for name in series_names:
        total = sum(counts[name])
        pct[name] = [100.0 * v / total if total else 0.0 for v in counts[name]]

    n_series = len(series_names)
    n_bins = len(BIN_LABELS)
    x = np.arange(n_bins)
    width = 0.8 / n_series

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, name in enumerate(series_names):
        offset = (i - (n_series - 1) / 2) * width
        ax.bar(x + offset, pct[name], width=width, label=name, color=COLORS[name],
               edgecolor="black", linewidth=0.3)

    ax.set_xticks(x)
    ax.set_xticklabels(BIN_LABELS)
    ax.set_xlabel("Retrieval-stage cosine similarity bin")
    ax.set_ylabel("% of true pairs (within each series)")
    ax.set_title("Retrieval-stage cosine similarity of true NL/FL pairs, by project (before LLM judging)")
    ax.legend(fontsize=8, ncol=4, loc="upper left")
    fig.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out_path = FIGURES_DIR / f"true_pair_cosine_bins_grouped_6proj.{ext}"
        fig.savefig(out_path, dpi=200)
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
