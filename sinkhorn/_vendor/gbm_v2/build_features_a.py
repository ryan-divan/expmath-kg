"""
Category A: pairwise NL<->FL match-quality -- is this specific (NL i, Lean
j) pair a true FORMALIZES edge? (notes/nl_fl_signal_inventory.md section A,
extended by section G).

Starts from the existing candidate dataset (formalizes_pair_model/
nl_fl_dataset.csv, built by build_nl_fl_pairwise_dataset.py), which already
has cos, rr_forward, rr_reverse, rr_product, c_fwd, c_rev, jaccard_text,
nl_kind, lean_kind, label. This script adds the columns that don't exist
anywhere yet:

  - cos_zscore: (cos[i,j] - mean_j' cos[i,j']) / std_j' cos[i,j'] over the
    FULL npz row (every candidate in the project), not just this dataset's
    sampled candidate subset -- matches what a production ranker would see
    at inference time, when it scores the whole row.
  - kind_pair: nl_kind x lean_kind collapsed to the notes doc's verified
    binary structure (definition-like vs claim-like on each side), but kept
    as a genuine 4-valued categorical (def-def / def-thm / thm-def /
    thm-thm) per the build instruction, rather than a single "kinds match"
    boolean -- the doc's own finding was that definitions and claims behave
    very differently, in *both* directions.
  - label_name_jaccard / title_name_jaccard: token-set Jaccard between the
    NL environment's \\label{} slug (resp. optional bracketed title) and
    the candidate Lean declaration's unqualified (last-component) name.
  - rare_numeral_shared_count: count of distinct >=2-digit numerals
    appearing in both the NL LaTeX and the candidate's typeFull.
  - symbol_binder_jaccard: token-set Jaccard between single-letter/
    subscripted LaTeX symbols in the NL text and single-letter (optionally
    unicode-subscripted) identifiers in typeFull.

Simplification vs. the notes doc: symbol_binder_jaccard is computed against
typeFull only, not max(typeFull, raw Lean source) -- the raw-source variant
requires streaming every project's outputDir/*.json a second time (already
the slow part of category B's build), and typeFull-only was already shown
to be a real, independently-useful signal on its own in the notes doc; only
the *size* of the further improvement from adding raw source is left
unclaimed here.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import re
from pathlib import Path

import numpy as np
import pandas as pd

from npz_io import PROJECTS, REPO_ROOT, load_jsonl_df, load_npz

DATASET_PATH = REPO_ROOT / "formalizes_pair_model" / "nl_fl_dataset.csv"

DEF_LIKE_NL = {"definition"}
DEF_LIKE_LEAN = {"def", "inductive"}

WORD_SPLIT_RE = re.compile(r"[^a-zA-Z0-9]+")
CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
TITLE_RE = re.compile(r"^\\begin\{[a-zA-Z*]+\}\[([^\]]*)\]")
NUMERAL_RE = re.compile(r"\b\d{2,}\b")
NL_SYMBOL_RE = re.compile(r"\$\\?([A-Za-z]+)(?:[_^]\{?([0-9]+)\}?)?\$")
SUBSCRIPT_DIGITS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
TYPE_SYMBOL_RE = re.compile(r"\b([A-Za-z])([₀-₉]*)\b")


def tokenize_identifier(s):
    if not s:
        return set()
    s = CAMEL_RE.sub(" ", s)
    parts = [p.lower() for p in WORD_SPLIT_RE.split(s) if p]
    return set(parts)


def last_component(lean_name):
    return lean_name.rsplit(".", 1)[-1]


def jaccard(a, b):
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def kind_pair(nl_kind, lean_kind):
    nl_side = "def" if nl_kind in DEF_LIKE_NL else "thm"
    lean_side = "def" if lean_kind in DEF_LIKE_LEAN else "thm"
    return f"{nl_side}_{lean_side}"


def extract_title(nl_text):
    m = TITLE_RE.match(nl_text or "")
    return m.group(1) if m else ""


def extract_numerals(text):
    return set(NUMERAL_RE.findall(text or ""))


def extract_nl_symbols(nl_text):
    out = set()
    for base, sub in NL_SYMBOL_RE.findall(nl_text or ""):
        out.add(f"{base}_{sub}" if sub else base)
    return out


def extract_type_symbols(type_full):
    out = set()
    for base, sub in TYPE_SYMBOL_RE.findall(type_full or ""):
        sub_norm = sub.translate(SUBSCRIPT_DIGITS)
        out.add(f"{base}_{sub_norm}" if sub_norm else base)
    return out


def build_project_lookup(project):
    d = load_npz(project)
    jdf = load_jsonl_df(project)
    nl_index = {nl_id: i for i, nl_id in enumerate(d["nl_id"])}

    row_mean = d["cos"].mean(axis=1)
    row_std = d["cos"].std(axis=1)
    row_std_safe = np.where(row_std < 1e-6, 1.0, row_std)

    nl_labels_tok = {}
    nl_title_tok = {}
    nl_numerals = {}
    nl_symbols = {}
    for i, nl_id in enumerate(d["nl_id"]):
        labels = d["nl_labels"][i] or []
        nl_labels_tok[nl_id] = set().union(*[tokenize_identifier(l) for l in labels]) if len(labels) else set()
        nl_title_tok[nl_id] = tokenize_identifier(extract_title(d["nl_text"][i]))
        nl_numerals[nl_id] = extract_numerals(d["nl_text"][i])
        nl_symbols[nl_id] = extract_nl_symbols(d["nl_text"][i])

    return {
        "nl_index": nl_index,
        "row_mean": row_mean,
        "row_std_safe": row_std_safe,
        "nl_labels_tok": nl_labels_tok,
        "nl_title_tok": nl_title_tok,
        "nl_numerals": nl_numerals,
        "nl_symbols": nl_symbols,
        "jsonl": jdf,
    }


def augment_project(df_project, lookup):
    out_rows = []
    for row in df_project.itertuples(index=False):
        i = lookup["nl_index"][row.nl_id]
        cos_z = (row.cos - lookup["row_mean"][i]) / lookup["row_std_safe"][i]

        name_tok = tokenize_identifier(last_component(row.lean_name))
        label_jacc = jaccard(lookup["nl_labels_tok"].get(row.nl_id, set()), name_tok)
        title_jacc = jaccard(lookup["nl_title_tok"].get(row.nl_id, set()), name_tok)

        type_full = lookup["jsonl"].loc[row.lean_name, "typeFull"] if row.lean_name in lookup["jsonl"].index else ""
        type_numerals = extract_numerals(type_full)
        shared_numerals = len(lookup["nl_numerals"].get(row.nl_id, set()) & type_numerals)
        type_symbols = extract_type_symbols(type_full)
        symbol_jacc = jaccard(lookup["nl_symbols"].get(row.nl_id, set()), type_symbols)

        out_rows.append({
            "cos_zscore": cos_z,
            "kind_pair": kind_pair(row.nl_kind, row.lean_kind),
            "label_name_jaccard": label_jacc,
            "title_name_jaccard": title_jacc,
            "rare_numeral_shared_count": shared_numerals,
            "symbol_binder_jaccard": symbol_jacc,
        })
    return pd.DataFrame(out_rows)


def build_all():
    base = pd.read_csv(DATASET_PATH)
    base = base[base["database"].isin(PROJECTS)].reset_index(drop=True)
    augmented_parts = []
    for project in PROJECTS:
        proj_df = base[base["database"] == project]
        lookup = build_project_lookup(project)
        augmented_parts.append(augment_project(proj_df, lookup))
    augmented = pd.concat(augmented_parts, ignore_index=True)
    full = pd.concat([base.reset_index(drop=True), augmented], axis=1)
    return full


CATEGORICAL_COLS = ["kind_pair"]
NUMERIC_FEATURE_COLS = [
    "cos", "rr_product", "cos_zscore", "jaccard_text",
    "label_name_jaccard", "title_name_jaccard",
    "rare_numeral_shared_count", "symbol_binder_jaccard",
]
MONOTONE_MAP = {
    "cos": 1, "rr_product": 1, "cos_zscore": 1, "jaccard_text": 1,
    "label_name_jaccard": 1, "title_name_jaccard": 1,
    "rare_numeral_shared_count": 1, "symbol_binder_jaccard": 1,
}

if __name__ == "__main__":
    df = build_all()
    df.to_csv(REPO_ROOT / "formalizes_gbm_v2" / "category_a.csv", index=False)
    print(df.shape)
    print(df.groupby("database")["label"].mean())
    print(df["kind_pair"].value_counts())
