"""
Category E: NL-node existence -- is NL node i formalized by ANY FL
declaration at all? (notes/nl_fl_signal_inventory.md section E, extended by
section K).

Live signals only: nl_kind, NL statement length, cos row-max ("strength of
best match"), punctuation count, combined \\label{}/\\ref{} count. Dropped
per the build decision: cos row z-score and contained-environment length
(both explicitly null/reversed in the notes doc's own testing), GBM, and
graph_ppr.

Target: the pass-3 `formalized_v2` label (npz-resolved OR resolves to a real
declaration in the project's vendored Mathlib checkout) -- the notes doc's
own conclusion was that this is the correct label; the earlier npz-only
`truth` label undercounts every Mathlib-cited row.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import re

import numpy as np
import pandas as pd

from npz_io import PROJECTS, REPO_ROOT, load_formalized_v2, load_npz

PUNCT_RE = re.compile(r"[.,:]")
LABEL_REF_RE = re.compile(r"\\label\{|\\ref\{")


def build_project(project):
    d = load_npz(project)
    formalized_v2 = load_formalized_v2(project)
    cos = d["cos"]
    nl_text = d["nl_text"]
    nl_kind = d["nl_kind"]

    row_max_cos = cos.max(axis=1)

    rows = []
    for i in range(len(nl_text)):
        text = nl_text[i] or ""
        rows.append({
            "database": project,
            "nl_id": d["nl_id"][i],
            "nl_kind": nl_kind[i],
            "nl_length": len(text),
            "cos_row_max": float(row_max_cos[i]),
            "punct_count": len(PUNCT_RE.findall(text)),
            "label_ref_count": len(LABEL_REF_RE.findall(text)),
            "label": int(bool(formalized_v2[i])),
        })
    return pd.DataFrame(rows)


def build_all():
    return pd.concat([build_project(p) for p in PROJECTS], ignore_index=True)


CATEGORICAL_COLS = ["nl_kind"]
NUMERIC_FEATURE_COLS = ["nl_length", "cos_row_max", "punct_count", "label_ref_count"]

# Both length and best-match strength are unambiguous, monotonic-in-the-notes
# signals; punctuation/label-ref count were flagged as weak and not
# consistently directional across projects, so no monotone prior is forced
# on those two -- let the model decide per-project-mix behavior instead of
# imposing a global direction the data doesn't clearly support.
MONOTONE_MAP = {"nl_length": 1, "cos_row_max": 1}

if __name__ == "__main__":
    df = build_all()
    df.to_csv(REPO_ROOT / "formalizes_gbm_v2" / "category_e.csv", index=False)
    print(df.shape)
    print(df.groupby("database")["label"].mean())
