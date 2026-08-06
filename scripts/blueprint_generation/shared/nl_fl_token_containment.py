"""
Genuine NL-FL token-containment feature -- the thing originally asked for and
mislabeled earlier (rr_forward/rr_reverse/rr_product in the npz turned out to
be something else; see nl_fl_metric_robustness_check.py).

The exact original pipeline described in
formalizes_multi_export/combined_features_metadata.md renders each FL
declaration's `type_syntax` property through `informalization.surface.
render_syntax` to get English-prose text, then BPE-tokenizes both sides.
That pipeline is NOT reproducible for the six target projects: `type_syntax`
does not exist on their LeanDeclaration nodes (checked directly against
Neo4j: 0/2677 on brownian-motion) -- these databases only carry `type_full`
(the newer schema; see lean-finder/kg_corpus.py's docstring, which explains
the type_full/type_syntax schema split). The `informalization` package's
source files are also gone from this repo (only __pycache__/*.pyc remain),
though the bytecode itself still loads fine on this machine's Python 3.13 --
moot here since there's no type_syntax to feed it anyway.

What this computes instead: token containment between each NL statement's
raw LaTeX (nl_text, already in the npz) and each Lean declaration's raw
pretty-printed type (`typeFull` in lean-finder/data/<project>.jsonl, keyed by
declaration name) -- i.e. lexical overlap against Lean syntax directly,
not against informalized English prose. This is a genuinely different
signal from cos/rr_* (raw text overlap vs. a trained embedding), just not
the exact artifact originally described. Both sides: LaTeX blueprint
scaffolding (\\begin{...}/\\end{...}/\\label{...}/\\uses{...}/\\leanok)
stripped from NL text, a minimal stopword list applied at the whole-word
level before BPE encoding (lowercased). The stopword list deliberately
excludes words that read as ordinary stopwords but are load-bearing math
vocabulary in this domain (in, onto, such, then, if, and, or, not, every,
all, some) -- this repo has hit that exact bug before (see memory:
stopword_math_terms) and it is not being repeated here.

Tokenizer: delta-lab-ai/lean-finder's tokenizer.json (the actual model used
to build these similarity matrices, per the npz's `model` field), loaded via
the `tokenizers` library from the local HF cache -- not the "final_adapter"
copy the original pipeline mentioned (that's gone too), but the base
tokenizer for the same model, which is what actually matters for a BPE
vocab (fine-tuning does not change the tokenizer).

Containment matrices, computed via a shared-vocabulary sparse bag-of-tokens
matrix per project (same technique as dependency_overlap_metrics.py's
build_matrix, generalized to two corpora sharing one vocabulary) rather than
a per-pair loop, since a dense (n_nl, n_lean) output needs one matmul, not
n_nl*n_lean tokenizer calls:
  c_fwd[i,j]  = |tokens(nl_i) & tokens(fl_j)| / |tokens(nl_i)|   (NL found in FL)
  c_rev[i,j]  = |tokens(nl_i) & tokens(fl_j)| / |tokens(fl_j)|   (FL found in NL)
  jaccard[i,j]= |tokens(nl_i) & tokens(fl_j)| / |tokens(nl_i) | tokens(fl_j)|

Usage (as a module): from nl_fl_token_containment import compute_containment
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[3]
LEAN_FINDER_DATA_DIR = REPO_ROOT / "lean-finder" / "data"
TOKENIZER_MODEL = "delta-lab-ai/lean-finder"

_BLUEPRINT_SCAFFOLD_RE = re.compile(
    r"\\begin\{[^}]*\}(\[[^\]]*\])?|\\end\{[^}]*\}|\\label\{[^}]*\}|\\uses\{[^}]*\}|\\lean\{[^}]*\}|\\leanok"
)
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_']*")

# Ordinary function words only. Deliberately excludes anything that is a
# stopword in general English but load-bearing math vocabulary here (in,
# onto, such, then, if, and, or, not, every, all, some, iff, exists) -- see
# memory: stopword_math_terms (this repo already made this mistake once in
# the now-lost get_features.py).
_STOPWORDS = frozenset({
    "a", "an", "the", "of", "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "with", "as", "by", "from", "to", "at",
    "it", "its", "which", "who", "whom", "on", "for",
})
_STOPWORD_RE = re.compile(r"\b(" + "|".join(_STOPWORDS) + r")\b")


def clean_nl_text(text):
    text = _BLUEPRINT_SCAFFOLD_RE.sub(" ", text)
    text = _STOPWORD_RE.sub(" ", text.lower())
    return text


def clean_fl_text(text):
    return _STOPWORD_RE.sub(" ", text.lower())


@lru_cache(maxsize=1)
def load_tokenizer():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    path = hf_hub_download(repo_id=TOKENIZER_MODEL, filename="tokenizer.json")
    return Tokenizer.from_file(path)


def _token_id_sets(texts, tokenizer):
    encodings = tokenizer.encode_batch(list(texts))
    return [set(e.ids) for e in encodings]


def _build_sparse(token_id_sets, vocab):
    rows, cols = [], []
    for i, ids in enumerate(token_id_sets):
        for tok in ids:
            col = vocab.setdefault(tok, len(vocab))
            rows.append(i)
            cols.append(col)
    data = np.ones(len(rows), dtype=np.float32)
    matrix = sparse.csr_matrix((data, (rows, cols)), shape=(len(token_id_sets), len(vocab)), dtype=np.float32)
    return matrix


def load_fl_type_full(project):
    """name -> typeFull, from lean-finder/data/<project>.jsonl (already
    local, same corpus the npz's lean_name column was built from -- no
    Neo4j round-trip needed)."""
    path = LEAN_FINDER_DATA_DIR / f"{project}.jsonl"
    name_to_type = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            name_to_type[d["name"]] = d.get("typeFull") or ""
    return name_to_type


def compute_containment(nl_texts, fl_texts):
    """nl_texts: array-like of n_nl raw NL LaTeX strings.
    fl_texts: array-like of n_lean raw Lean typeFull strings (same order as
    the target project's npz lean_name column).
    Returns (c_fwd, c_rev, jaccard_text), each (n_nl, n_lean) float32."""
    tokenizer = load_tokenizer()
    nl_clean = [clean_nl_text(t) for t in nl_texts]
    fl_clean = [clean_fl_text(t) for t in fl_texts]

    nl_id_sets = _token_id_sets(nl_clean, tokenizer)
    fl_id_sets = _token_id_sets(fl_clean, tokenizer)

    vocab = {}
    nl_matrix = _build_sparse(nl_id_sets, vocab)
    fl_matrix = _build_sparse(fl_id_sets, vocab)
    # pad both to the final shared vocab size (vocab may have grown after nl_matrix was built)
    if nl_matrix.shape[1] < len(vocab):
        nl_matrix.resize((nl_matrix.shape[0], len(vocab)))
    if fl_matrix.shape[1] < len(vocab):
        fl_matrix.resize((fl_matrix.shape[0], len(vocab)))

    nl_sizes = np.asarray(nl_matrix.sum(axis=1)).ravel()
    fl_sizes = np.asarray(fl_matrix.sum(axis=1)).ravel()
    inter = np.asarray((nl_matrix @ fl_matrix.T).todense(), dtype=np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        c_fwd = np.where(nl_sizes[:, None] > 0, inter / nl_sizes[:, None], 0.0)
        c_rev = np.where(fl_sizes[None, :] > 0, inter / fl_sizes[None, :], 0.0)
        union = nl_sizes[:, None] + fl_sizes[None, :] - inter
        jaccard = np.where(union > 0, inter / union, 0.0)

    return c_fwd.astype(np.float32), c_rev.astype(np.float32), jaccard.astype(np.float32)
