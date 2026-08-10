"""
Computes ALL 9 category-A features densely, for every (NL, FL) pair in one
project -- not just the sampled ~36-candidates-per-row subset in
formalizes_pair_model/nl_fl_dataset.csv. Needed to run a real assignment
algorithm (Hungarian) over the full bipartite graph, where every NL row must
be scored against every FL column, not just a pre-selected candidate pool.

cos and rr_product are already dense in the npz. jaccard_text reuses
nl_fl_token_containment.py's compute_containment, which is *already*
vectorized as one sparse matmul over the full dense matrix (not a per-pair
loop) -- exactly the machinery needed here, unmodified. label_name_jaccard/
title_name_jaccard/symbol_binder_jaccard/rare_numeral_shared_count use the
same sparse-matmul trick generalized to plain string tokens instead of BPE
ids (see dense_string_overlap below) -- a per-pair Python loop would be
5.7M-plus iterations across all 6 projects and is not attempted.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import numpy as np
from scipy import sparse

from build_features_a import (
    extract_nl_symbols, extract_numerals, extract_title, extract_type_symbols,
    last_component, tokenize_identifier,
)
from nl_fl_token_containment import compute_containment, load_fl_type_full
from npz_io import load_jsonl_df, load_npz

KIND_PAIR_VALUES = ["def_def", "def_thm", "thm_def", "thm_thm"]
DEF_LIKE_NL = {"definition"}
DEF_LIKE_LEAN = {"def", "inductive"}


def _build_sparse(token_sets, vocab):
    rows, cols = [], []
    for i, toks in enumerate(token_sets):
        for t in toks:
            col = vocab.setdefault(t, len(vocab))
            rows.append(i)
            cols.append(col)
    data = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(token_sets), len(vocab)), dtype=np.float32)


def dense_string_overlap(nl_token_sets, fl_token_sets, mode):
    """mode='jaccard' or 'count'. Same shared-vocabulary sparse-matmul
    pattern as nl_fl_token_containment.compute_containment, generalized to
    arbitrary string tokens (identifier words, numerals, symbols) instead of
    BPE ids."""
    vocab = {}
    nl_m = _build_sparse(nl_token_sets, vocab)
    fl_m = _build_sparse(fl_token_sets, vocab)
    if nl_m.shape[1] < len(vocab):
        nl_m.resize((nl_m.shape[0], len(vocab)))
    if fl_m.shape[1] < len(vocab):
        fl_m.resize((fl_m.shape[0], len(vocab)))
    inter = np.asarray((nl_m @ fl_m.T).todense(), dtype=np.float32)
    if mode == "count":
        return inter
    nl_sizes = np.asarray(nl_m.sum(axis=1)).ravel()
    fl_sizes = np.asarray(fl_m.sum(axis=1)).ravel()
    union = nl_sizes[:, None] + fl_sizes[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def compute_dense_features(project, corpus=None):
    """Returns (feature_matrices: dict[name -> (n_nl,n_lean) float32 array],
    feature_cols: ordered list of column names matching training).

    `corpus` overrides where the declaration JSONL is read from; it defaults to
    `project`, so every existing caller is unchanged.  See `npz_io.load_jsonl_df`.
    """
    d = load_npz(project)
    jdf = load_jsonl_df(project, corpus)
    nl_text = d["nl_text"]
    nl_kind = d["nl_kind"]
    lean_name = d["lean_name"]
    lean_kind = d["lean_kind"]
    n_nl, n_lean = len(nl_text), len(lean_name)

    cos = d["cos"].astype(np.float32)
    rr_product = d["rr_product"].astype(np.float32)
    row_mean = cos.mean(axis=1, keepdims=True)
    row_std = cos.std(axis=1, keepdims=True)
    row_std_safe = np.where(row_std < 1e-6, 1.0, row_std)
    cos_zscore = (cos - row_mean) / row_std_safe

    type_full_list = [jdf.loc[n, "typeFull"] if n in jdf.index else "" for n in lean_name]
    _, _, jaccard_text = compute_containment(nl_text.tolist(), type_full_list)

    nl_label_tokens = [
        set().union(*[tokenize_identifier(l) for l in (d["nl_labels"][i] or [])])
        if len(d["nl_labels"][i] or []) else set()
        for i in range(n_nl)
    ]
    nl_title_tokens = [tokenize_identifier(extract_title(nl_text[i])) for i in range(n_nl)]
    nl_numeral_tokens = [extract_numerals(nl_text[i]) for i in range(n_nl)]
    nl_symbol_tokens = [extract_nl_symbols(nl_text[i]) for i in range(n_nl)]

    lean_name_tokens = [tokenize_identifier(last_component(n)) for n in lean_name]
    lean_numeral_tokens = [extract_numerals(t) for t in type_full_list]
    lean_symbol_tokens = [extract_type_symbols(t) for t in type_full_list]

    label_name_jaccard = dense_string_overlap(nl_label_tokens, lean_name_tokens, "jaccard")
    title_name_jaccard = dense_string_overlap(nl_title_tokens, lean_name_tokens, "jaccard")
    rare_numeral_shared_count = dense_string_overlap(nl_numeral_tokens, lean_numeral_tokens, "count")
    symbol_binder_jaccard = dense_string_overlap(nl_symbol_tokens, lean_symbol_tokens, "jaccard")

    nl_side = np.array(["def" if k in DEF_LIKE_NL else "thm" for k in nl_kind])
    lean_side = np.array(["def" if k in DEF_LIKE_LEAN else "thm" for k in lean_kind])
    kind_pair_dummies = {}
    for value in KIND_PAIR_VALUES:
        nl_val, lean_val = value.split("_")
        kind_pair_dummies[f"kind_pair_{value}"] = (
            (nl_side[:, None] == nl_val) & (lean_side[None, :] == lean_val)
        ).astype(np.float32)

    features = {
        "cos": cos, "rr_product": rr_product, "cos_zscore": cos_zscore,
        "jaccard_text": jaccard_text, "label_name_jaccard": label_name_jaccard,
        "title_name_jaccard": title_name_jaccard,
        "rare_numeral_shared_count": rare_numeral_shared_count,
        "symbol_binder_jaccard": symbol_binder_jaccard,
        **kind_pair_dummies,
    }
    feature_cols = [
        "cos", "rr_product", "cos_zscore", "jaccard_text",
        "label_name_jaccard", "title_name_jaccard",
        "rare_numeral_shared_count", "symbol_binder_jaccard",
    ] + [f"kind_pair_{v}" for v in KIND_PAIR_VALUES]
    return features, feature_cols, lean_name
