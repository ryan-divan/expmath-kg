# Paper results — final (2026-10-05)

Every row evaluated leave-one-project-out over the six blueprint projects;
everything fit from labels is selected inside each fold. The hybrid's triage
band is chosen per fold by realized F2: on the five training projects, the
(t_accept, t_reject) that maximizes F2 using the LLM's actual verdicts. Both LLM
rows are fresh runs on `claude-opus-5-5` (Vertex, effort high, `\label`/`\lean`/
`\uses`/`\leanok` stripped from prompts); all calls returned valid verdicts.
Metrics pooled by summing TP/FP/FN over the six held-out folds against all
1,680 reference edges. Cost at first-party list price ($4 / $20 per MTok).

## Table I

| Model | P | R | F1 | F2 | API cost |
|---|---|---|---|---|---|
| Lean Finder cosine | 0.293 | 0.652 | 0.405 | 0.524 | – |
| LLM Judge (Opus 5) | 0.694 | 0.874 | 0.774 | 0.831 | $98.91 |
| LLM Judge (Opus 5.5) | 0.721 | 0.866 | 0.787 | 0.832 | $68.57 |
| Deterministic pipeline | 0.695 | 0.774 | 0.733 | 0.757 | – |
| Hybrid pipeline (Opus 5) | 0.821 | 0.801 | 0.811 | 0.805 | $42.91 |
| Hybrid pipeline (Opus 5.5) | 0.837 | 0.796 | 0.816 | 0.804 | $28.23 |

Hybrid vs LLM judge, Opus 5.5: +11.6 P, +2.9 F1, −7.0 R, −2.8 F2, at 41% of the API cost.
Hybrid vs LLM judge, Opus 5: +12.7 P, +3.7 F1, −7.3 R, −2.6 F2, at 43% of the API cost.
Deterministic vs LLM judge (Opus 5.5): −2.6 P, −9.2 R, −5.4 F1, −7.5 F2, no API cost.

Both models run with the identical method: same prompts (markup stripped),
effort high, and the hybrid band chosen per fold by realized F2 from that
model's own verdicts -- which selected the same per-fold bands for both.

## Table VI (precision / recall per held-out project)

| Project | Cosine | Deterministic | LLM Judge (5.5) | Hybrid (5.5) | LLM Judge (5) | Hybrid (5) |
|---|---|---|---|---|---|---|
| Brownian motion | .223 / .808 | .667 / .804 | .661 / .899 | .810 / .866 | .615 / .920 | .784 / .870 |
| Carleson | .414 / .353 | .619 / .622 | .856 / .698 | .838 / .651 | .857 / .706 | .808 / .655 |
| ErgodicTheory | .309 / .755 | .809 / .856 | .751 / .917 | .842 / .870 | .748 / .913 | .835 / .872 |
| Fermat's Last Thm. | .281 / .742 | .473 / .914 | .559 / .907 | .798 / .861 | .515 / .927 | .788 / .887 |
| PFR | .338 / .512 | .799 / .609 | .864 / .867 | .914 / .641 | .799 / .879 | .889 / .645 |
| Sphere eversion | .395 / .395 | .591 / .679 | .509 / .728 | .803 / .704 | .500 / .778 | .773 / .716 |

## Table II (adjudication load) and §IV-C counts

| Project | LLM-routed share of top-10 slots |
|---|---|
| Brownian motion | 9.5% |
| Carleson | 21.9% |
| ErgodicTheory | 7.5% |
| Fermat's Last Thm. | 14.3% |
| PFR | 10.7% |
| Sphere eversion | 15.5% |
| Total | 11.0% (2,099 of 19,110) |

* No-call accepts: 853 at 87.8% precision; no-call rejects: 16,158.
* Statements needing an LLM call: 1,246 of 1,932 (64.5%); 0.036% of the
  5.81M candidate pairs reach the LLM.
* Recall cap: 10.4% of true edges are outside the GBM's top-10 (8.6% outside
  the top-20); with a perfect LLM over the full top-10 the cap is 0.896; at the
  0.05 reject threshold it is 0.816.

## Table III (Tao's *Analysis I*, 545 core edges, nothing fit on Tao)

| Model | P | R | F1 | F2 | API cost |
|---|---|---|---|---|---|
| Lean Finder cosine | 0.402 | 0.323 | 0.358 | 0.336 | – |
| Lean Finder + Opus 5 (LLM judge) | 0.672 | 0.743 | 0.706 | 0.728 | $17.22 |
| Lean Finder + Opus 5.5 (LLM judge) | 0.672 | 0.739 | 0.704 | 0.725 | $11.33 |
| Deterministic pipeline | 0.594 | 0.400 | 0.478 | 0.428 | – |
| Hybrid pipeline (Opus 5) | 0.727 | 0.459 | 0.562 | 0.495 | $7.97 |
| Hybrid pipeline (Opus 5.5) | 0.732 | 0.453 | 0.560 | 0.490 | $5.54 |

On Tao the LLM judge has the best recall, F1 and F2; the hybrid has the best
precision. The hybrid's recall is capped by the GBM front end, which ranks Tao's
true edges below raw cosine (top-10 recall .622 vs .768; see
`claude/lopo-code-fixes.md`).

Settings are the all-six picks: cosine τ = 0.874; t_a = 0.05, t_b = 0.15;
hybrid band (0.90, 0.05). Exercises/examples excluded from truth and
predictions (988 → 545 edges). 17 core edges are on `remark` statements,
which the a-priori gate excludes; Tao has no NL proof text.

## Selected settings (six projects)

* Deterministic (t_a, t_b): brownian (0.10, 0.20), carleson (0.05, 0.15),
  ergodic (0.05, 0.05), flt (0.05, 0.05), pfr (0.05, 0.10), sphere (0.05, 0.15).
* Hybrid band (t_accept, t_reject): brownian (0.80, 0.05), carleson (0.90, 0.05),
  ergodic (0.70, 0.05), flt (0.80, 0.05), pfr (0.80, 0.05), sphere (0.80, 0.05).
* Cosine τ per fold: 0.860–0.875.
* Hard gates (a priori): NL remark / example / *-intro; Lean ctor.

## API cost

Per-run costs, computed from the token usage stored with each statement's final
verdict at first-party list price: `results/llm_costs.md`
(`hybrid_pipeline/cost_summary.py`).

## Source files

* Hybrid verdicts and results: `hybrid_pipeline/data/*_realized_f2*`
  (bands selected by `hybrid_pipeline/relative_band_eval.py --tol 0`, using
  `hybrid_pipeline/fill_inner_verdicts.py` for complete training-side verdicts;
  rows built by `hybrid_pipeline/build_realized_f2_rows.py`; run with
  `hybrid_pipeline/run_nested_opus55.py --tag _realized_f2`).
* Tao hybrid: `hybrid_pipeline/data/tao_*_fixed_0.90_0.05*`
  (`tao_transfer.py --band 0.90 0.05`).
* Other rows as in `paper_table1_lopo_2026-10-04.md`.
