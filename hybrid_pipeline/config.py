"""Shared configuration for the hybrid GBM-A + LLM triage pipeline.

Thresholds default to the K=10 / t_accept=0.90 / t_reject=0.05 operating
point identified by ../gbm_v2/triage_pipeline_oracle.py's sweep
(../gbm_v2/../formalizes_gbm_v2/triage_pipeline_oracle_sweep.csv): pooled
precision 0.985 / recall 0.822 under a perfect-oracle gray zone, at ~1.4
LLM calls per NL row -- the cheapest point that already clears the no-LLM
Hungarian baseline (P=0.83, R=0.71 in hungarian_match_results.csv) on both
precision and recall. Lower T_REJECT (0.02) buys recall up to ~0.87 for
~3x more calls; see the sweep CSV for the full frontier before changing
these.
"""
from __future__ import annotations

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent / "scripts" / "blueprint_generation"))
import _pathsetup  # noqa: F401

from pathlib import Path

from npz_io import REPO_ROOT

TOP_K = 10
T_ACCEPT = 0.90
T_REJECT = 0.05

GBM_V2_DIR = REPO_ROOT / "formalizes_gbm_v2"
CATEGORY_A_CSV = GBM_V2_DIR / "category_a.csv"

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
