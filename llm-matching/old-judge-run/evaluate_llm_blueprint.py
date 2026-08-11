"""Evaluate the LLM blueprint judge (call_llm_blueprint_judge.py's output) against the real
blueprint's ground truth (`true_fl_idx`, carried through from matching/data/<project>.npz's
`truth` column - see collect_llm_blueprint_candidates.py).

Reads data/llm_blueprint_verdicts_all7proj_20260806_gemini-2.5-pro.jsonl. For each NL row, the LLM produced a 10-slot binary
match/no_match call (`verdict.candidates[i].verdict`); ground truth is a set of true FL indices
(`true_fl_idx`) that may be empty, a singleton, or span multiple entries, and may include indices
outside the top-10 shown to the model at all (a retrieval-stage ceiling, not a judge failure).

Metrics computed (see README's "Evaluation against blueprint" plus the extra ones proposed
alongside it):

  1. Slot-level precision / recall / F1 / accuracy - treat each of the 10 shown candidates as one
     binary classification (matches the requested "% edges correct (precision)").
  2. Row-level Hamming/edit distance + normalized accuracy - the requested "edit distance /
     accuracy": since predicted and true vectors are already position-aligned (same 10 slots, same
     order), edit distance IS Hamming distance here, no alignment step needed.
  3. Row-level exact-match accuracy - stricter than #2, credits a row only when the full 10-slot
     vector is exactly right.
  4. Retrieval-ceiling-adjusted recall - per-edge (one vote per true_fl_idx, not per row), computed
     twice: over ALL true edges, and over only the edges actually shown in the top-10 (the LLM
     cannot recover a true edge it was never shown).
  5. Per-project breakdown of all of the above.
  6. Confidence calibration - Brier score + reliability bins for both the per-candidate "match"
     confidence and the overall_verdict confidence.
  7. Baseline comparison - plain top-1-cosine ("always call rank-1 the only match") scored on the
     same rows, plus a paired McNemar test against the LLM's per-row exact-match correctness.
  8. Bootstrap 95% CIs (row-level resampling, so correlated slots within a row resample together)
     on slot-level precision/recall/F1.
  9. Confidently-wrong rate - of the rows where the true FL was shown but not recovered, how many
     point at a wrong candidate instead of safely saying no_match on all 10? Missing safely and
     missing by misdirection are different failure modes downstream.
 10. False no_match-verdict rate - of rows where the true FL is actually shown, how often does the
     top-level overall_verdict come out "no_match" (the label a downstream step would branch on,
     not just the per-candidate slot).
 11. Hit-vs-miss confidence split - mean per-candidate confidence for matches that were actually
     correct vs. matches that weren't; a model whose confidence doesn't separate the two isn't a
     usable filter for auto-accepting matches later.
 12. Stage-2 agreement on true positives - reads data/llm_blueprint_verified_all7proj_20260806_gemini-2.5-pro.jsonl (the
     matcher+judge pairing from call_llm_judge_verify.py). For candidates stage 1 marked "match",
     does stage 2's soundness_confidence track whether the match was actually correct? Currently a
     5-row pilot, so treat as directional only.

    python evaluate_llm_blueprint.py
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
VERDICTS_PATH = DATA_DIR / "llm_blueprint_verdicts_all7proj_20260806_gemini-2.5-pro.jsonl"
VERIFIED_PATH = DATA_DIR / "llm_blueprint_verified_all7proj_20260806_gemini-2.5-pro.jsonl"

N_BOOTSTRAP = 2000
SEED = 12345  # fixed LCG seed - Math.random()-free, deterministic across reruns


def _lcg(seed: int):
    """Tiny deterministic PRNG (no numpy/random dependency needed beyond stdlib, but avoids
    relying on global random state so reruns are reproducible)."""
    state = seed
    while True:
        state = (1103515245 * state + 12345) % (2 ** 31)
        yield state / (2 ** 31)


def load_rows() -> list[dict]:
    rows = []
    with open(VERDICTS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def load_verified_rows() -> list[dict]:
    """Stage-1+stage-2 paired output from call_llm_judge_verify.py. May not exist yet or may be a
    small pilot - callers should handle len() == 0."""
    if not VERIFIED_PATH.exists():
        return []
    rows = []
    with open(VERIFIED_PATH, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def slot_labels(row: dict) -> tuple[list[int], list[int], list[float | None]]:
    """Returns (true, pred, confidence) each length-10, aligned by position."""
    true_set = set(row["true_fl_idx"])
    true, pred, conf = [], [], []
    for c, cv in zip(row["candidates"], row["verdict"]["candidates"]):
        true.append(1 if c["fl_idx"] in true_set else 0)
        pred.append(1 if cv["verdict"] == "match" else 0)
        conf.append(cv.get("confidence"))
    return true, pred, conf


def confusion(rows: list[dict]) -> dict:
    tp = fp = tn = fn = 0
    for row in rows:
        true, pred, _ = slot_labels(row)
        for t, p in zip(true, pred):
            if p == 1 and t == 1:
                tp += 1
            elif p == 1 and t == 0:
                fp += 1
            elif p == 0 and t == 1:
                fn += 1
            else:
                tn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def prf1(cm: dict) -> dict:
    tp, fp, fn = cm["tp"], cm["fp"], cm["fn"]
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) and not math.isnan(precision) and not math.isnan(recall) else float("nan")
    accuracy = (cm["tp"] + cm["tn"]) / sum(cm.values()) if sum(cm.values()) else float("nan")
    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy}


def row_edit_distance_stats(rows: list[dict]) -> dict:
    hammings = []
    exact_matches = 0
    for row in rows:
        true, pred, _ = slot_labels(row)
        h = sum(1 for t, p in zip(true, pred) if t != p)
        hammings.append(h)
        if h == 0:
            exact_matches += 1
    n = len(hammings)
    mean_h = sum(hammings) / n if n else float("nan")
    return {
        "n_rows": n,
        "mean_edit_distance": mean_h,
        "mean_slot_accuracy": 1 - mean_h / 10 if n else float("nan"),
        "exact_match_rows": exact_matches,
        "exact_match_rate": exact_matches / n if n else float("nan"),
    }


def retrieval_ceiling_recall(rows: list[dict]) -> dict:
    """Recall computed per true FORMALIZES edge (one vote per true_fl_idx entry, not one vote per
    row), plus the raw retrieval ceiling itself.

    A true edge is "recoverable" only if its fl_idx is among the 10 shown candidates; edges outside
    the top-10 are guaranteed misses (a retrieval-stage gap, not a judge failure). Counting per edge
    rather than per row fixes two undercounts the row-level version had: (1) a row with ZERO
    recoverable true edges contributed nothing to confusion()'s fn at all (no candidate slot could
    ever equal an unshown fl_idx), and (2) a row with SOME but not all true edges shown -- e.g.
    true_fl_idx={5, 99}, only 5 in the top-10 -- was counted as fully "recoverable" and its missing
    99 silently vanished from every count, not just the fully-unrecoverable ones."""
    n_true_edges = n_recoverable_edges = n_hit_recoverable = 0
    n_rows_with_ground_truth = 0
    for row in rows:
        true_set = set(row["true_fl_idx"])
        if not true_set:
            continue
        n_rows_with_ground_truth += 1
        shown = {c["fl_idx"] for c in row["candidates"]}
        matched = {c["fl_idx"] for c, cv in zip(row["candidates"], row["verdict"]["candidates"]) if cv["verdict"] == "match"}
        for fl_idx in true_set:
            n_true_edges += 1
            if fl_idx in shown:
                n_recoverable_edges += 1
                if fl_idx in matched:
                    n_hit_recoverable += 1

    return {
        "n_rows_with_ground_truth": n_rows_with_ground_truth,
        "n_true_edges": n_true_edges,
        "n_unrecoverable_edges": n_true_edges - n_recoverable_edges,
        "cosine_recall_at_10": n_recoverable_edges / n_true_edges if n_true_edges else float("nan"),
        "llm_recall_over_recoverable_edges_only": n_hit_recoverable / n_recoverable_edges if n_recoverable_edges else float("nan"),
        "llm_recall_over_all_true_edges": n_hit_recoverable / n_true_edges if n_true_edges else float("nan"),
    }


def verdict_vs_truth_crosstab(rows: list[dict]) -> dict:
    tab = defaultdict(int)
    for row in rows:
        n_true = len(row["true_fl_idx"])
        bucket = "0" if n_true == 0 else ("1" if n_true == 1 else "2+")
        tab[(bucket, row["verdict"]["overall_verdict"])] += 1
    return dict(tab)


def brier_and_calibration(rows: list[dict], n_bins: int = 5) -> dict:
    """Per-candidate confidence calibration: only defined where the LLM emitted a confidence
    (i.e. verdict == "match"). Brier score treats "is this match actually correct" as the binary
    outcome being predicted by `confidence`."""
    pairs = []  # (confidence, correct)
    for row in rows:
        true_set = set(row["true_fl_idx"])
        for c, cv in zip(row["candidates"], row["verdict"]["candidates"]):
            if cv["verdict"] == "match" and cv.get("confidence") is not None:
                correct = 1 if c["fl_idx"] in true_set else 0
                pairs.append((float(cv["confidence"]), correct))

    if not pairs:
        return {"n": 0}

    brier = sum((p - y) ** 2 for p, y in pairs) / len(pairs)

    bins = [[] for _ in range(n_bins)]
    for p, y in pairs:
        idx = min(int(p * n_bins), n_bins - 1)
        bins[idx].append((p, y))
    reliability = []
    for i, b in enumerate(bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        if b:
            mean_conf = sum(p for p, _ in b) / len(b)
            mean_acc = sum(y for _, y in b) / len(b)
        else:
            mean_conf = mean_acc = None
        reliability.append({"bin": f"[{lo:.1f},{hi:.1f})", "n": len(b), "mean_confidence": mean_conf, "mean_accuracy": mean_acc})

    return {"n": len(pairs), "brier_score": brier, "reliability_bins": reliability}


def baseline_top1_cosine(rows: list[dict]) -> dict:
    """Naive baseline: call ONLY the rank-1-cosine candidate a match, everything else no_match.
    Scored with the exact same slot-level machinery as the LLM, for an apples-to-apples number."""
    baseline_rows = []
    for row in rows:
        pred_candidates = []
        for c, cv in zip(row["candidates"], row["verdict"]["candidates"]):
            pred_candidates.append({"fl_idx": c["fl_idx"], "verdict": "match" if c["position"] == 1 else "no_match"})
        baseline_rows.append({"true_fl_idx": row["true_fl_idx"], "candidates": row["candidates"], "verdict": {"candidates": pred_candidates}})
    cm = confusion(baseline_rows)
    return {"confusion": cm, **prf1(cm)}


def mcnemar_row_exact_match(rows: list[dict]) -> dict:
    """Paired test: for each row, is the LLM's exact-match verdict correct, and is the top-1-cosine
    baseline's? McNemar's test compares the two paired binary correctness sequences (same rows),
    which is the right test here since both methods are evaluated on identical items rather than
    independent samples."""
    b = c = 0  # b: LLM right & baseline wrong; c: LLM wrong & baseline right
    for row in rows:
        true_set = set(row["true_fl_idx"])
        true, pred, _ = slot_labels(row)
        llm_exact = all(t == p for t, p in zip(true, pred))
        baseline_pred = [1 if cand["position"] == 1 else 0 for cand in row["candidates"]]
        baseline_exact = all(t == p for t, p in zip(true, baseline_pred))
        if llm_exact and not baseline_exact:
            b += 1
        elif not llm_exact and baseline_exact:
            c += 1
    if b + c == 0:
        return {"b_llm_right_baseline_wrong": b, "c_llm_wrong_baseline_right": c, "chi2": 0.0, "note": "no discordant pairs"}
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)  # continuity-corrected McNemar
    return {"b_llm_right_baseline_wrong": b, "c_llm_wrong_baseline_right": c, "chi2": chi2}


def bootstrap_ci(rows: list[dict], n_iter: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    """Row-level resampling with replacement (not slot-level - slots within one row are
    correlated, so resampling rows preserves that structure) for 95% CIs on precision/recall/F1."""
    rng = _lcg(seed)
    n = len(rows)
    precisions, recalls, f1s = [], [], []
    for _ in range(n_iter):
        sample = [rows[int(next(rng) * n)] for _ in range(n)]
        cm = confusion(sample)
        m = prf1(cm)
        if not math.isnan(m["precision"]):
            precisions.append(m["precision"])
        if not math.isnan(m["recall"]):
            recalls.append(m["recall"])
        if not math.isnan(m["f1"]):
            f1s.append(m["f1"])

    def ci(values):
        if not values:
            return None
        s = sorted(values)
        lo = s[int(0.025 * len(s))]
        hi = s[int(0.975 * len(s)) - 1]
        return (lo, hi)

    return {"precision_95ci": ci(precisions), "recall_95ci": ci(recalls), "f1_95ci": ci(f1s)}


def confidently_wrong_rate(rows: list[dict]) -> dict:
    """Of rows where the true FL is actually in the top-10 (recoverable) but the matcher didn't
    mark it "match" (a recall miss), how often does it point at a wrong candidate instead of
    leaving all 10 as no_match? Safe misses and confidently-wrong misses matter differently to
    anything consuming this output downstream."""
    recoverable = [r for r in rows if set(r["true_fl_idx"]) & {c["fl_idx"] for c in r["candidates"]}]
    missed = []
    for row in recoverable:
        true_set = set(row["true_fl_idx"])
        hit = any(c["fl_idx"] in true_set and cv["verdict"] == "match"
                  for c, cv in zip(row["candidates"], row["verdict"]["candidates"]))
        if not hit:
            missed.append(row)
    confidently_wrong = sum(
        1 for row in missed if any(cv["verdict"] == "match" for cv in row["verdict"]["candidates"])
    )
    n_missed = len(missed)
    return {
        "n_recoverable_rows": len(recoverable),
        "n_missed_true_pair": n_missed,
        "n_missed_with_wrong_match_instead": confidently_wrong,
        "confidently_wrong_rate_of_misses": confidently_wrong / n_missed if n_missed else float("nan"),
        "safe_no_match_rate_of_misses": (n_missed - confidently_wrong) / n_missed if n_missed else float("nan"),
    }


def false_no_match_verdict_rate(rows: list[dict]) -> dict:
    """Of rows where the true FL is actually shown to the model, how often does the top-level
    overall_verdict come out "no_match" - the label a downstream step would branch on, not just
    the per-candidate slot that recall already measures."""
    recoverable = [r for r in rows if set(r["true_fl_idx"]) & {c["fl_idx"] for c in r["candidates"]}]
    n_false_no_match = sum(1 for r in recoverable if r["verdict"]["overall_verdict"] == "no_match")
    return {
        "n_recoverable_rows": len(recoverable),
        "n_false_no_match_verdict": n_false_no_match,
        "false_no_match_verdict_rate": n_false_no_match / len(recoverable) if recoverable else float("nan"),
    }


def hit_vs_miss_confidence(rows: list[dict]) -> dict:
    """Among all candidates marked "match", split confidence by whether the match was actually
    correct (hit) or not (false match). A model whose confidence doesn't separate the two isn't a
    usable filter for auto-accepting matches later."""
    hit_conf, miss_conf = [], []
    for row in rows:
        true_set = set(row["true_fl_idx"])
        for c, cv in zip(row["candidates"], row["verdict"]["candidates"]):
            if cv["verdict"] == "match" and cv.get("confidence") is not None:
                (hit_conf if c["fl_idx"] in true_set else miss_conf).append(float(cv["confidence"]))

    def mean(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    return {
        "n_hits": len(hit_conf),
        "mean_confidence_hits": mean(hit_conf),
        "n_false_matches": len(miss_conf),
        "mean_confidence_false_matches": mean(miss_conf),
        "confidence_gap": mean(hit_conf) - mean(miss_conf) if hit_conf and miss_conf else float("nan"),
    }


def stage2_agreement_on_true_positives(verified_rows: list[dict]) -> dict:
    """For candidates stage 1 marked "match", does stage 2's soundness_confidence track whether
    the match was actually correct? If the judge is just as confident on wrong matches as on right
    ones, it isn't adding a useful filter on top of stage 1 - it's just adding noise."""
    hit_conf, false_match_conf = [], []
    for row in verified_rows:
        true_set = set(row["true_fl_idx"])
        for c, mv, vv in zip(row["candidates"], row["matcher_verdict"]["candidates"], row["verify"]["candidates"]):
            if mv["verdict"] == "match" and vv.get("soundness_confidence") is not None:
                target = hit_conf if c["fl_idx"] in true_set else false_match_conf
                target.append(float(vv["soundness_confidence"]))

    def mean(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    return {
        "n_rows": len(verified_rows),
        "n_hits": len(hit_conf),
        "mean_soundness_confidence_hits": mean(hit_conf),
        "n_false_matches": len(false_match_conf),
        "mean_soundness_confidence_false_matches": mean(false_match_conf),
    }


def per_project(rows: list[dict]) -> dict:
    by_project = defaultdict(list)
    for row in rows:
        by_project[row["project"]].append(row)
    out = {}
    for project, prows in sorted(by_project.items()):
        cm = confusion(prows)
        out[project] = {
            "n_rows": len(prows),
            **prf1(cm),
            **row_edit_distance_stats(prows),
            "retrieval_ceiling": retrieval_ceiling_recall(prows),
        }
    return out


def main(exclude_projects: set[str] | None = None):
    rows = load_rows()
    if exclude_projects:
        rows = [r for r in rows if r["project"] not in exclude_projects]
        print(f"Excluding projects: {sorted(exclude_projects)}")
    print(f"Loaded {len(rows)} judged rows from {VERDICTS_PATH}\n")

    print("=" * 70)
    print("1. SLOT-LEVEL (edge) precision / recall / F1 / accuracy")
    print("=" * 70)
    cm = confusion(rows)
    m = prf1(cm)
    print(f"confusion: {cm}")
    print(f"precision={m['precision']:.4f}  recall={m['recall']:.4f}  f1={m['f1']:.4f}  accuracy={m['accuracy']:.4f}")

    print("\n" + "=" * 70)
    print("2/3. ROW-LEVEL edit distance / accuracy / exact-match rate")
    print("=" * 70)
    print(row_edit_distance_stats(rows))

    print("\n" + "=" * 70)
    print("4. Retrieval-ceiling-adjusted recall")
    print("=" * 70)
    print(retrieval_ceiling_recall(rows))

    print("\n" + "=" * 70)
    print("5. Per-project breakdown")
    print("=" * 70)
    for project, stats in per_project(rows).items():
        print(f"  {project}: n={stats['n_rows']}  precision={stats['precision']:.3f}  "
              f"slot_recall={stats['recall']:.3f}  f1={stats['f1']:.3f}  "
              f"exact_match_rate={stats['exact_match_rate']:.3f}  "
              f"recall_over_all_true_edges={stats['retrieval_ceiling']['llm_recall_over_all_true_edges']:.3f}")

    print("\n" + "=" * 70)
    print("6. overall_verdict vs. ground-truth cardinality cross-tab")
    print("=" * 70)
    for (bucket, verdict), n in sorted(verdict_vs_truth_crosstab(rows).items()):
        print(f"  true_fl count={bucket:>3}  overall_verdict={verdict:<10} n={n}")

    print("\n" + "=" * 70)
    print("7. Confidence calibration (per-candidate match confidence)")
    print("=" * 70)
    calib = brier_and_calibration(rows)
    print(f"n={calib.get('n')}  brier_score={calib.get('brier_score')}")
    for b in calib.get("reliability_bins", []):
        print(f"  {b}")

    print("\n" + "=" * 70)
    print("8. Baseline comparison: top-1-cosine vs. LLM judge")
    print("=" * 70)
    print("baseline (top-1 cosine):", baseline_top1_cosine(rows))
    print("LLM judge:              ", {"confusion": cm, **m})
    print("McNemar (paired, row exact-match):", mcnemar_row_exact_match(rows))

    print("\n" + "=" * 70)
    print(f"9. Bootstrap 95% CIs (row-level resampling, n={N_BOOTSTRAP})")
    print("=" * 70)
    print(bootstrap_ci(rows))

    print("\n" + "=" * 70)
    print("10. Confidently-wrong rate (misses that point at a wrong candidate vs. safe no_match)")
    print("=" * 70)
    print(confidently_wrong_rate(rows))

    print("\n" + "=" * 70)
    print("11. False no_match-verdict rate (true FL shown, but overall_verdict says no_match)")
    print("=" * 70)
    print(false_no_match_verdict_rate(rows))

    print("\n" + "=" * 70)
    print("12. Hit-vs-miss confidence split")
    print("=" * 70)
    print(hit_vs_miss_confidence(rows))

    print("\n" + "=" * 70)
    print(f"13. Stage-2 agreement on true positives ({VERIFIED_PATH.name})")
    print("=" * 70)
    verified_rows = load_verified_rows()
    if exclude_projects:
        verified_rows = [r for r in verified_rows if r["project"] not in exclude_projects]
    if verified_rows:
        if len(verified_rows) < 30:
            print(f"(pilot only, n={len(verified_rows)} - treat as directional)")
        print(stage2_agreement_on_true_positives(verified_rows))
    else:
        print(f"no data at {VERIFIED_PATH}, skipping")

    summary = {
        "n_rows": len(rows),
        "slot_level": {"confusion": cm, **m},
        "row_level": row_edit_distance_stats(rows),
        "retrieval_ceiling": retrieval_ceiling_recall(rows),
        "per_project": per_project(rows),
        "verdict_vs_truth_crosstab": {f"{k[0]}|{k[1]}": v for k, v in verdict_vs_truth_crosstab(rows).items()},
        "calibration": calib,
        "baseline_top1_cosine": baseline_top1_cosine(rows),
        "mcnemar_vs_baseline": mcnemar_row_exact_match(rows),
        "bootstrap_ci": bootstrap_ci(rows),
        "confidently_wrong_rate": confidently_wrong_rate(rows),
        "false_no_match_verdict_rate": false_no_match_verdict_rate(rows),
        "hit_vs_miss_confidence": hit_vs_miss_confidence(rows),
        "stage2_agreement_on_true_positives": (
            stage2_agreement_on_true_positives(verified_rows) if verified_rows else None
        ),
    }
    projects_label = "excl-" + "-".join(sorted(exclude_projects)) if exclude_projects else "all7proj"
    out_path = DATA_DIR / f"evaluation_summary_{projects_label}_20260806_gemini-2.5-pro.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote full summary to {out_path}")


if __name__ == "__main__":
    main()
