"""
Category D: NL-node multiplicity -- GIVEN NL node i is formalized by at
least one local FL declaration, how many should be expected?
(notes/nl_fl_signal_inventory.md section D).

Live signals only: NL statement length, nested numbered sub-environment
label count. The raw undifferentiated nested-\\begin{}-count was explicitly
retracted in the notes doc (a carleson-specific artifact) -- not included.

Framed as count regression (Poisson objective), per the "meaningful weighted
output, not just classification" requirement: the target is the actual
expected number of local FL declarations, not a multi-vs-single binary.

Scope, matching the notes doc exactly: restricted to NL rows with at least
one *locally*-resolved match (len(truth[i]) >= 1) -- a Mathlib-only match
has no local count to speak of, so it's out of scope for "how many local
declarations formalize this," not a multiplicity of zero.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import re

import pandas as pd

from npz_io import PROJECTS, REPO_ROOT, load_npz

NUMBERED_ENV_RE = re.compile(
    r"\\begin\{(equation|align|gather|multline|enumerate)\}(.*?)\\end\{\1\}",
    re.DOTALL,
)
LABEL_RE = re.compile(r"\\label\{")


def strip_outer_wrapper(text):
    """nl_text is the full outer environment, e.g.
    '\\begin{lemma}[Title]\\label{x}\\n...\\n\\end{lemma}' -- strip the outer
    \\begin{...}[...] opening and closing \\end{...} so nested-environment
    matching below only sees genuinely *nested* environments, not the outer
    one itself."""
    text = re.sub(r"^\\begin\{[a-zA-Z*]+\}(\[[^\]]*\])?", "", text, count=1)
    text = re.sub(r"\\end\{[a-zA-Z*]+\}\s*$", "", text, count=1)
    return text


def nested_numbered_label_count(nl_text):
    body = strip_outer_wrapper(nl_text or "")
    count = 0
    for _, inner in NUMBERED_ENV_RE.findall(body):
        count += len(LABEL_RE.findall(inner))
    return count


def build_project(project):
    d = load_npz(project)
    nl_text = d["nl_text"]
    truth = d["truth"]

    rows = []
    for i in range(len(nl_text)):
        degree = len(truth[i])
        if degree < 1:
            continue
        text = nl_text[i] or ""
        rows.append({
            "database": project,
            "nl_id": d["nl_id"][i],
            "nl_length": len(text),
            "nested_numbered_label_count": nested_numbered_label_count(text),
            "label": degree,
        })
    return pd.DataFrame(rows)


def build_all():
    return pd.concat([build_project(p) for p in PROJECTS], ignore_index=True)


CATEGORICAL_COLS = []
NUMERIC_FEATURE_COLS = ["nl_length", "nested_numbered_label_count"]

# Both signals are monotonic-increasing in the notes doc (longer statements
# and more labeled sub-claims both raise expected multiplicity, never lower
# it).
MONOTONE_MAP = {"nl_length": 1, "nested_numbered_label_count": 1}

if __name__ == "__main__":
    df = build_all()
    df.to_csv(REPO_ROOT / "formalizes_gbm_v2" / "category_d.csv", index=False)
    print(df.shape)
    print(df.groupby("database")["label"].agg(["mean", "max", "count"]))
    print("nested label count > 0:", (df["nested_numbered_label_count"] > 0).sum())
