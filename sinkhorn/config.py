r"""Frozen hyperparameters for the shipped arm. Do not tune these here.

Every value below was selected leave-one-project-out over six annotated projects
(ergodic-theory, brownian-motion, carleson, flt, pfr, sphere-eversion) and is
reported at F2 0.7646 LOPO / 0.7651 fixed, precision 0.6376, recall 0.8054, on
1932 statements carrying 1680 true edges. Provenance for each:

  Z         the dustbin price. Swept; 0.4 wins. Setting it from F2 decision
            theory instead scores 0.7020, because `z` is a SHORTLISTING bar
            feeding a precision filter and must therefore be set by recall.
  GAMMA     the extraction ratio. LOPO picks 0.4 on four folds of six and 0.2 on
            two; F2 is flat over [0.1, 0.4] so 0.4 is taken as the fixed value.
            Derivable from the F2 break-even odds as q*/(1-q*) = 0.175, which
            lands within one false positive of the tuned value.
  CAP       inert: caps of 2, 3 and 4 give bit-identical output. GAMMA does all
            the selection. Kept only as a guard against pathological rows.
  EXCLUSIVE one statement per declaration. Relaxing it is a pure precision loss:
            only 11 declarations in the whole corpus are the true target of more
            than one statement (22 of 1680 edges).
  EPS       the entropic regulariser. The F2 curve is unimodal with a plateau at
            0.02-0.03; annealing schedules terminating here are bit-identical to
            the fixed solve. Below 0.02 every extra prediction is a false
            positive, and the sink-Hungarian is the eps -> 0 limit.
  ITERS     80. Doubling to 240 changes no prediction at eps = 0.03.
  TOP_K     the ICM shortlist. FIXED, not tuned: folds disagree about it and
            letting them choose cost 0.0050 in transfer.
  LAM_REL   0, ALWAYS. This is the weight on the blueprint's `\uses` edges, which
            are not an admissible signal. `energy.model.Weights` defaults it to
            0.03, so it must be passed explicitly at every construction site.

The energy's own weights (mu, lam_col, lam_coh) are `Weights`' defaults and are
already the LOPO optimum: retuning them against final F2 reselects the shipped
values on four to six folds of six and scores 0.7585, below the control.
"""

from __future__ import annotations

# --- transport ------------------------------------------------------------
Z = 0.4
EPS = 0.03
ITERS = 80
ROW_MASS = 1.0

# --- extraction -----------------------------------------------------------
GAMMA = 0.4
CAP = 3
EXCLUSIVE = True

# --- energy descent -------------------------------------------------------
TOP_K = 120
LAM_REL = 0.0
MIN_ASSIGN = 0

# --- projects carrying annotations, used to train the pair scorer ---------
#: `formalizes_gbm_v2/category_a.csv` contains exactly these. A database not in
#: this list is scored by a model trained on all six; one that IS in it is
#: scored leave-one-out, so a project is never scored by a model that saw it.
LABELLED = ("ergodic-theory", "brownian-motion", "carleson",
            "flt", "pfr", "sphere-eversion")

#: Reference numbers for the six, so a run on a known database can be checked.
REFERENCE = {"f2": 0.7646, "f2_fixed": 0.7651,
             "precision": 0.6376, "recall": 0.8054,
             "tp": 1353, "fp": 769, "fn": 327}
