"""Shared configuration for the hybrid GBM-A + LLM triage pipeline.

Band selection rule: the cheapest (t_accept, t_reject) -- fewest gray-zone
candidates per NL row -- whose perfect-oracle precision AND recall both beat
the no-LLM deterministic pipeline. For the leave-one-project-out evaluation
nested_triage.py applies that rule inside each fold, on the training
projects only. The constants below (0.90, 0.05) are the historical band,
hand-picked on the pooled six-project oracle sweep
(../scripts/blueprint_generation/gbm_v2/triage_pipeline_oracle.py); they
read the held-out projects' labels and are kept only for scoring unlabeled
corpora (score_and_triage_database.py) until replaced by the all-six pick.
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
