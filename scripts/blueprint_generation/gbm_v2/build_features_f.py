"""
Category F: FL-node existence -- does Lean declaration j formalize ANY NL
node at all? (notes/nl_fl_signal_inventory.md section F)

Signals included (auto-generated-name pattern, lean_kind, typeFull length,
namespace depth) all live: verified real and strong in the notes doc. GBM
itself, graph_ppr, and every untested/didn't-pan-out signal are excluded per
the build decision.

Target: 1 if this declaration's column index appears in `truth[i]` for any
NL row i in this project, else 0 -- i.e. "is a true FORMALIZES target for at
least one blueprint statement." This is a project-local-only label (deriving
an FL-side equivalent of the Mathlib-aware `formalized_v2` isn't meaningful
here, since a Mathlib declaration is never a candidate row in this project's
own `lean_name` population to begin with).
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import re

import numpy as np
import pandas as pd

from npz_io import PROJECTS, REPO_ROOT, load_jsonl_df, load_npz

# Same family of Lean elaborator auto-generated suffixes named in the notes
# doc, plus the handful of obviously-same-family siblings (recOn, brecOn,
# binductionOn, below/ibelow) that share the exact mechanism.
AUTOGEN_PATTERNS = [
    re.compile(r"\.eq_\d+$"),
    re.compile(r"\.injEq$"),
    re.compile(r"\.congr_simp$"),
    re.compile(r"\.rec$"),
    re.compile(r"\.recOn$"),
    re.compile(r"\.recAux$"),
    re.compile(r"\.brecOn$"),
    re.compile(r"\.binductionOn$"),
    re.compile(r"\.sizeOf_spec$"),
    re.compile(r"\.noConfusion$"),
    re.compile(r"\.casesOn$"),
    re.compile(r"\.below$"),
    re.compile(r"\.ibelow$"),
]


def is_autogen_name(name):
    return any(p.search(name) for p in AUTOGEN_PATTERNS)


def build_project(project):
    d = load_npz(project)
    jdf = load_jsonl_df(project)
    lean_names = d["lean_name"]
    lean_kinds = d["lean_kind"]

    formalized_cols = set()
    for matches in d["truth"]:
        formalized_cols.update(int(c) for c in matches)

    rows = []
    for j, name in enumerate(lean_names):
        info = jdf.loc[name]
        type_full = info["typeFull"] if isinstance(info["typeFull"], str) else ""
        rows.append({
            "database": project,
            "lean_name": name,
            "lean_kind": lean_kinds[j],
            "is_autogen_name": int(is_autogen_name(name)),
            "type_full_length": len(type_full),
            "namespace_depth": name.count("."),
            "label": int(j in formalized_cols),
        })
    return pd.DataFrame(rows)


def build_all():
    return pd.concat([build_project(p) for p in PROJECTS], ignore_index=True)


CATEGORICAL_COLS = ["lean_kind"]
NUMERIC_FEATURE_COLS = ["is_autogen_name", "type_full_length", "namespace_depth"]

# Monotonic priors, applied in train_gbm_models.py: longer typeFull and
# shallower namespace depth should never *decrease* the predicted
# probability of being a real formalization target, per the notes doc's
# monotonic, unambiguous verdicts for both.
MONOTONE_MAP = {"type_full_length": 1, "namespace_depth": -1}

if __name__ == "__main__":
    df = build_all()
    df.to_csv(REPO_ROOT / "formalizes_gbm_v2" / "category_f.csv", index=False)
    print(df.shape)
    print(df.groupby("database")["label"].mean())
