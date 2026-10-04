# Paper Table I / VI — leave-one-project-out, recomputed 2026-10-04

All four rows evaluated leave-one-project-out over the six blueprint projects;
everything fit from labels (GBMs, sample weights, fills, t_a/t_b, cosine τ,
triage band) is selected inside each fold. Metrics pooled by summing TP/FP/FN
over the six held-out folds against all 1,680 reference edges (misses outside a
method's candidate set count; predictions on statements with no recorded match
are false positives). Machine: Apple M4 Max, .venv (xgboost 3.4.0).

LLM rows: fresh runs on `claude-opus-5-5` via Vertex AI (project
brcl-cstm-r-seas-cs-alpha, region global), effort "high", adaptive thinking,
structured output; `\label{}`, `\lean{}`, `\uses{}`, `\leanok` stripped from every
NL statement. 2,940 calls, all valid, 0 refusals, 0 errors. Cost at first-party
list price ($4 / $20 per MTok); Vertex bills at partner rates.

## Table I

| Model | P | R | F1 | F2 | API cost |
|---|---|---|---|---|---|
| Lean Finder cosine (τ per fold, 0.860–0.875) | 0.293 | 0.652 | 0.405 | 0.524 | – |
| LLM Judge (Opus 5.5, prompt v3, cosine-ranked top-10) | 0.721 | 0.866 | 0.787 | 0.832 | $68.57 |
| Deterministic pipeline (fully nested) | 0.695 | 0.774 | 0.733 | 0.757 | – |
| Hybrid pipeline (Opus 5.5, per-fold triage band) | 0.815 | 0.798 | 0.806 | 0.801 | $22.74 |

Hybrid vs LLM judge: +9.4 P, +1.9 F1, −6.8 R, −3.1 F2, at 33% of the API cost.

## Table VI (precision / recall per held-out project)

| Project | Cosine | Deterministic | LLM Judge | Hybrid |
|---|---|---|---|---|
| Brownian motion | .223 / .808 | .667 / .804 | .661 / .899 | .756 / .851 |
| Carleson | .414 / .353 | .619 / .622 | .856 / .698 | .771 / .651 |
| ErgodicTheory | .309 / .755 | .809 / .856 | .751 / .917 | .839 / .872 |
| Fermat's Last Thm. | .281 / .742 | .473 / .914 | .559 / .907 | .768 / .901 |
| PFR | .338 / .512 | .799 / .609 | .864 / .867 | .919 / .641 |
| Sphere eversion | .395 / .395 | .591 / .679 | .509 / .728 | .814 / .704 |

## Table III (Tao's Analysis I, transfer — nothing fit on Tao)

Scored as before against `tao-analysis` :FORMALIZES edges, core framing
(subkinds exercise/exer/example/examples dropped from truth and predictions:
545 of 988 edges). Pipelines applied unchanged with their all-six settings:
cosine τ = 0.874; deterministic t_a = 0.05, t_b = 0.15 with GBM-A / GBM-B /
joint model fit on all six; hybrid band (t_accept, t_reject) = (0.70, 0.15),
picked over all six by the same rule. Code: `hybrid_pipeline/tao_transfer.py`
(`prepare` / `run` / `score`).

| Model | P | R | F1 | F2 | API cost |
|---|---|---|---|---|---|
| Lean Finder cosine | 0.402 | 0.323 | 0.358 | 0.336 | – |
| Deterministic pipeline | 0.594 | 0.400 | 0.478 | 0.428 | – |
| Hybrid pipeline (Opus 5.5) | 0.750 | 0.314 | 0.442 | 0.355 | $2.70 |

Hybrid: 126 accepted, 152 gray candidates on 138 statements (138 calls, all
valid after one retry of a malformed response), 2,612 auto-rejected.
The hybrid has the best precision; the deterministic pipeline the best recall,
F1 and F2. Disclosures: 17 core edges formalize `remark` statements, which the
a-priori gate excludes; Tao has no blueprint, so its statements have no NL
proof text (proof_length 0); Lean-side features from `analysis-main/kg`.

## Selected settings

* Deterministic (t_a, t_b) per fold: brownian (0.10, 0.20), carleson (0.05, 0.15),
  ergodic (0.05, 0.05), flt (0.05, 0.05), pfr (0.05, 0.10), sphere (0.05, 0.15).
  All-six operating point (model fit to all six projects): t_a = 0.05, t_b = 0.15.
* Hybrid triage band per fold (t_accept, t_reject): (0.70, 0.05), brownian
  (0.70, 0.15). Gray zone: 1,565 candidates on 1,008 NL statements (1,008 calls).
* Cosine τ for transfer to a new corpus (all six): 0.874.
* Hard gates (a priori): NL remark / example / *-intro; Lean ctor.

## Source files

| row | code | results |
|---|---|---|
| cosine | `scripts/blueprint_generation/baselines/cosine_threshold_lopo.py` | `formalizes_gbm_v2/cosine_threshold_lopo_results.csv` |
| deterministic | `scripts/blueprint_generation/gbm_v2/hungarian_match_a.py` (→ `nested_lopo.py`) | `formalizes_gbm_v2/hungarian_match_results.csv` |
| LLM judge | `llm-matching/baselines/run_judge_opus55.py` | `llm-matching/baselines/data/opus55_judge_results.csv`, verdicts `opus55_judge_cache.json` |
| hybrid | `hybrid_pipeline/nested_triage.py` → `hybrid_pipeline/run_nested_opus55.py` | `hybrid_pipeline/data/nested_hybrid_results.csv`, verdicts `nested_verdicts_claude_opus_5_5.jsonl`, `nested_opus55_cache.json` |

Re-scoring without new API calls: `run_judge_opus55.py --score-only`,
`run_nested_opus55.py --score-only`.

Known disclosures: the judge's prompt v3 / ordering and the hybrid prompt were
developed on these six projects; feature screening and XGBoost settings were
chosen with all six in view (fixed constants, not tuned per fold).
