# -*- coding: utf-8 -*-
"""Retrieval-stage cosine separability: true (ground-truth) NL/FL pairs vs. false/
negative candidates (every other candidate slot shown, including from rows with no
ground truth at all), before LLM judging. Companion to plot_true_pair_cosine_bins.py
and plot_true_pair_cosine_bins_grouped.py (same bins, same source data) - this one
adds the false-candidate side so the two distributions can be compared directly,
per user instruction 2026-08-10 ("show the non-match cosine distribution next to
the true-pair one").

Produces:
  - true_vs_false_cosine_bins_6proj.pdf/png   - 2x3 grid, one panel per project,
    true vs false overlaid (grouped bars, % within each series)
  - true_vs_false_cosine_bins_aggregate.pdf/png - single chart, true vs false
    aggregated across all 6 projects

    python plot_true_vs_false_cosine_bins.py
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

TRUE_COLOR = "#2E7D32"   # green - true pairs
FALSE_COLOR = "#B71C1C"  # red - false/negative candidates


def bin_of(cos: float) -> int:
    if cos < 0.5:
        return 0
    for i in range(1, len(BIN_EDGES)):
        if BIN_EDGES[i - 1] <= cos < BIN_EDGES[i]:
            return i
    return len(BIN_LABELS) - 1


def load_counts():
    rows = [json.loads(l) for l in open(CANDIDATES_PATH, "r", encoding="utf-8")]
    rows = [r for r in rows if r["project"] != "localic-caratheodory"]

    true_counts = {p: [0] * len(BIN_LABELS) for p in PROJECTS}
    false_counts = {p: [0] * len(BIN_LABELS) for p in PROJECTS}
    for row in rows:
        true_set = set(row["true_fl_idx"])
        p = row["project"]
        for c in row["candidates"]:
            cos = c.get("cos")
            if cos is None:
                continue
            b = bin_of(cos)
            if c["fl_idx"] in true_set:
                true_counts[p][b] += 1
            else:
                false_counts[p][b] += 1
    return true_counts, false_counts


def to_pct(counts):
    total = sum(counts)
    return [100.0 * v / total if total else 0.0 for v in counts]


def per_project_panel(true_counts, false_counts):
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.2), sharey=False)
    x = np.arange(len(BIN_LABELS))
    width = 0.38
    for ax, project in zip(axes.flat, PROJECTS):
        true_pct = to_pct(true_counts[project])
        false_pct = to_pct(false_counts[project])
        ax.bar(x - width / 2, true_pct, width=width, label="True pairs", color=TRUE_COLOR, edgecolor="black", linewidth=0.3)
        ax.bar(x + width / 2, false_pct, width=width, label="False candidates", color=FALSE_COLOR, edgecolor="black", linewidth=0.3)
        ax.set_title(project, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(BIN_LABELS, rotation=45, ha="right", fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_ylabel("%", fontsize=8)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("True pairs vs. false candidates: retrieval-stage cosine similarity, by project", fontsize=11, y=1.06)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        out_path = FIGURES_DIR / f"true_vs_false_cosine_bins_6proj.{ext}"
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"wrote {out_path}")


def aggregate_chart(true_counts, false_counts):
    true_agg = [sum(true_counts[p][i] for p in PROJECTS) for i in range(len(BIN_LABELS))]
    false_agg = [sum(false_counts[p][i] for p in PROJECTS) for i in range(len(BIN_LABELS))]
    true_pct = to_pct(true_agg)
    false_pct = to_pct(false_agg)

    x = np.arange(len(BIN_LABELS))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    bars_t = ax.bar(x - width / 2, true_pct, width=width, label=f"True pairs (n={sum(true_agg)})",
                     color=TRUE_COLOR, edgecolor="black", linewidth=0.4)
    bars_f = ax.bar(x + width / 2, false_pct, width=width, label=f"False candidates (n={sum(false_agg)})",
                     color=FALSE_COLOR, edgecolor="black", linewidth=0.4)
    for bars, vals in [(bars_t, true_pct), (bars_f, false_pct)]:
        for bar, v in zip(bars, vals):
            ax.annotate(f"{v:.1f}", (bar.get_x() + bar.get_width() / 2, v), ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(BIN_LABELS)
    ax.set_xlabel("Retrieval-stage cosine similarity bin")
    ax.set_ylabel("% of series total")
    ax.legend(fontsize=9)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        out_path = FIGURES_DIR / f"true_vs_false_cosine_bins_aggregate.{ext}"
        fig.savefig(out_path, dpi=200)
        print(f"wrote {out_path}")

    return true_agg, false_agg


def main():
    true_counts, false_counts = load_counts()

    print("=== false/negative candidate counts per project per bin ===")
    print(f"{'bin':<10}" + "".join(f"{p:>16}" for p in PROJECTS) + f"{'total':>10}")
    for i, lbl in enumerate(BIN_LABELS):
        vals = [false_counts[p][i] for p in PROJECTS]
        print(f"{lbl:<10}" + "".join(f"{v:>16}" for v in vals) + f"{sum(vals):>10}")
    tot = [sum(false_counts[p]) for p in PROJECTS]
    print("TOTAL".ljust(10) + "".join(f"{v:>16}" for v in tot) + f"{sum(tot):>10}")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    per_project_panel(true_counts, false_counts)
    true_agg, false_agg = aggregate_chart(true_counts, false_counts)

    print("\n=== aggregate percentages ===")
    print("true pct :", [round(v, 2) for v in to_pct(true_agg)])
    print("false pct:", [round(v, 2) for v in to_pct(false_agg)])


if __name__ == "__main__":
    main()
