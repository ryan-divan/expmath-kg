"""
Per-NL-row text-structure features for the joint (second-slot) GBM, computed
for EVERY NL row of a project from its own LaTeX alone -- no truth, no
\\uses{} graph.

These replace the columns of the old frozen formalizes_gbm_v2/
second_slot_joint.csv, whose builder was lost and whose text features were
filled only for rows with a recorded match (every unannotated row carried
NaN, median-filled at training time -- so the values themselves encoded
annotation status). The definitions below were re-derived from the column
names and checked against that CSV's non-null rows (agreement in brackets):

  nl_length                    len(nl_text)                         [1.000]
  nested_numbered_label_count  build_features_d's definition       [1.000]
  n_labels_any                 count of \\label{ in nl_text          [1.000]
  n_items                      count of \\item                       [1.000]
  n_commas                     count of ","                         [1.000]
  title_word_count             words in the [Title] bracket         [1.000]
  n_and_conj                   count of the word "and"              [1.000]
  n_env_any                    nested numbered environments         [0.988]
  has_ordinal_claim            "first/second/third claim|part|..."  [0.987]
  has_similarly                "similarly" in the NL proof          [1.000]
  proof_length                 characters in the NL proof           [0.988*]
  n_list_markers               (i)/(a)/(1)-style markers            [0.822]

n_list_markers is the one feature whose original definition could not be
recovered; this is a clean, documented replacement rather than a copy.
*proof_length matched the old values only while the proof still carried its
leanblueprint markup (\\uses{...}, \\lean{...}, \\leanok, ...). That markup is
now stripped first -- \\uses lists are the forbidden graph and \\leanok marks
formalization status -- so proof_length deliberately departs from the old CSV.
`fanin` (in-degree of the blueprint \\uses{} graph) is deliberately absent:
\\uses edges are not allowed as a signal.

The NL proof is the \\begin{proof}...\\end{proof} block that immediately
follows the statement's environment in the project's blueprint sources
(projects/<dir>/blueprint/**/*.tex), located via the statement's \\label.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import glob
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from build_features_d import nested_numbered_label_count, strip_outer_wrapper
from lean_source_features import project_dir
from npz_io import load_npz

TEXT_FEATURE_COLS = [
    "n_labels_any", "n_items", "n_list_markers", "n_env_any", "nested_numbered_label_count", "nl_length",
    "n_commas", "title_word_count", "n_and_conj", "has_ordinal_claim", "has_similarly", "proof_length",
]

_NUMBERED_ENV_RE = re.compile(r"\\begin\{(equation|align|gather|multline|enumerate)\}")
_ORDINAL_CLAIM_RE = re.compile(r"\b(first|second|third)\s+(claim|part|statement|assertion)", re.IGNORECASE)
_LIST_MARKER_RE = re.compile(r"\((?:[ivx]+|[a-z]|\d+)\)")
_OUTER_ENV_RE = re.compile(r"^\\begin\{([a-zA-Z*]+)\}")
_LABEL_RE = re.compile(r"\\label\{([^}]*)\}")
_PROOF_AFTER_RE = re.compile(r"(?:\s|%[^\n]*\n)*\\begin\{proof\}(.*?)\\end\{proof\}", re.DOTALL)
# leanblueprint annotations: \uses{} is the forbidden dependency graph, \lean{}
# names declarations, and \leanok/\mathlibok/\notready record formalization
# status. None may reach a feature.
_BLUEPRINT_MARKUP_RE = re.compile(r"\\(?:uses|lean)\{[^}]*\}|\\(?:leanok|mathlibok|notready)\b")


@lru_cache(maxsize=None)
def _blueprint_source(project):
    """Concatenated blueprint .tex; "" for a project without a blueprint (e.g.
    tao-analysis), whose statements then have no NL proof text."""
    files = sorted(glob.glob(str(project_dir(project) / "blueprint" / "**" / "*.tex"), recursive=True))
    return "\n".join(open(f, encoding="utf-8", errors="ignore").read() for f in files)


def nl_proof_text(project, nl_text):
    """The proof block directly after this statement in the blueprint, with
    leanblueprint annotations stripped, or "" if the statement has no label,
    cannot be found, or has no proof."""
    label = _LABEL_RE.search(nl_text)
    env = _OUTER_ENV_RE.match(nl_text)
    if not label or not env:
        return ""
    source = _blueprint_source(project)
    at = source.find("\\label{" + label.group(1) + "}")
    if at < 0:
        return ""
    end = source.find("\\end{" + env.group(1) + "}", at)
    if end < 0:
        return ""
    proof = _PROOF_AFTER_RE.match(source, end + len("\\end{" + env.group(1) + "}"))
    return _BLUEPRINT_MARKUP_RE.sub("", proof.group(1)) if proof else ""


def row_features(project, nl_text, nl_title):
    text = nl_text or ""
    body = strip_outer_wrapper(text)
    proof = nl_proof_text(project, text)
    return {
        "n_labels_any": text.count("\\label{"),
        "n_items": len(re.findall(r"\\item\b", text)),
        "n_list_markers": len(_LIST_MARKER_RE.findall(body)),
        "n_env_any": len(_NUMBERED_ENV_RE.findall(body)),
        "nested_numbered_label_count": nested_numbered_label_count(text),
        "nl_length": len(text),
        "n_commas": text.count(","),
        "title_word_count": len((nl_title or "").split()),
        "n_and_conj": len(re.findall(r"\band\b", text)),
        "has_ordinal_claim": float(bool(_ORDINAL_CLAIM_RE.search(text))),
        "has_similarly": float("similarly" in proof.lower()),
        "proof_length": len(proof),
    }


@lru_cache(maxsize=None)
def project_text_features(project):
    """DataFrame indexed by nl_row with TEXT_FEATURE_COLS, one row per NL row."""
    d = load_npz(project)
    rows = [row_features(project, str(t) if t is not None else "", str(ti) if ti is not None else "")
            for t, ti in zip(d["nl_text"], d["nl_title"])]
    return pd.DataFrame(rows, columns=TEXT_FEATURE_COLS).astype(np.float64)
