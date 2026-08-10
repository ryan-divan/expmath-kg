"""
Shared loaders for the per-project similarity-matrix npz files and the
lean-finder JSONL declaration dumps, used by all five build_features_*.py
scripts. Centralized so every category reads the exact same ground truth
(the pass-3, Mathlib-aware `formalized_v2` label -- see
notes/nl_fl_signal_inventory.md section K) rather than each script
re-deriving or subtly disagreeing on it.
"""

from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import _pathsetup  # noqa: F401

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
SIM_DIR = REPO_ROOT / "Google Drive Download" / "Finalized Datasets" / "similarity matrices"
JSONL_DIR = REPO_ROOT / "lean-finder" / "data"

# Excluded per project memory: equational-theories and
# localic-caratheodory-extensions are never used in pair analyses.
PROJECTS = ["brownian-motion", "carleson", "ergodic-theory", "flt", "pfr", "sphere-eversion"]


def load_npz(project):
    return np.load(SIM_DIR / f"{project}.npz", allow_pickle=True)


def load_formalized_v2(project):
    """Pass-3 NL-existence label: npz `truth`-resolved OR resolves to a real
    declaration in the project's vendored Mathlib checkout. Precomputed by
    resolve_formalizes_against_mathlib.py."""
    return np.load(SIM_DIR / f"{project}.formalized_v2.npy", allow_pickle=True)


def load_jsonl_df(project, corpus=None):
    """One row per FL declaration: name, kind, path, typeFull, docString.

    `project` names the Neo4j database (and so the `.npz`); `corpus` names the
    lean-finder corpus the declarations came from, and defaults to `project`.
    They coincide for the blueprint projects but not for mathlib, whose database
    is `mathlib-4.28` while its corpus and index are `mathlib4_28_0`.
    """
    rows = []
    with open(JSONL_DIR / f"{corpus or project}.jsonl", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            rows.append({
                "name": obj["name"],
                "kind": obj["kind"],
                "path": obj.get("path", ""),
                "typeFull": obj.get("typeFull", "") or "",
                "docString": obj.get("docString", "") or "",
            })
    df = pd.DataFrame(rows)
    return df.drop_duplicates(subset="name", keep="first").set_index("name")
