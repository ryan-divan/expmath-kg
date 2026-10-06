# Paper results — hybrid triage band fixed at (0.90, 0.05) (2026-10-05)

Same as `paper_table1_lopo_2026-10-04.md` except the hybrid pipeline's triage
band: instead of choosing (t_accept, t_reject) inside each leave-one-project-out
fold, every fold and Tao use the draft's band, t_accept = 0.90 and
t_reject = 0.05. Everything else is unchanged and still selected inside each
fold (cosine τ, deterministic t_a / t_b, all GBMs).

The wider band changes the gray zone, so it was judged fresh on
`claude-opus-5-5` (Vertex, effort high, `\label`/`\lean`/`\uses`/`\leanok`
stripped): 1,376 calls on the six projects, 265 on Tao, all valid. Scoring:
pooled TP/FP/FN over the six held-out folds against all 1,680 reference
edges. Cost at first-party list price ($4 / $20 per MTok).

Disclosure: the (0.90, 0.05) band was originally hand-picked on the pooled
six-project oracle sweep, so it is a fixed design choice, not a held-out
selection.

## Table I

| Model | P | R | F1 | F2 | API cost |
|---|---|---|---|---|---|
| Lean Finder cosine (τ per fold) | 0.293 | 0.652 | 0.405 | 0.524 | – |
| LLM Judge (Opus 5.5) | 0.721 | 0.866 | 0.787 | 0.832 | $68.57 |
| Deterministic pipeline | 0.695 | 0.774 | 0.733 | 0.757 | – |
| Hybrid pipeline (Opus 5.5, band 0.90 / 0.05) | 0.868 | 0.795 | 0.830 | 0.809 | $30.96 |

Hybrid vs LLM judge: +14.7 P, +4.3 F1, −7.1 R, −2.3 F2, at 45% of the API cost.
Hybrid triage: 573 auto-accepted, 2,379 gray candidates on 1,376 statements.

## Table VI (precision / recall per project)

| Project | Cosine | Deterministic | LLM Judge | Hybrid |
|---|---|---|---|---|
| Brownian motion | .223 / .808 | .667 / .804 | .661 / .899 | .816 / .870 |
| Carleson | .414 / .353 | .619 / .622 | .856 / .698 | .819 / .647 |
| ErgodicTheory | .309 / .755 | .809 / .856 | .751 / .917 | .914 / .867 |
| Fermat's Last Thm. | .281 / .742 | .473 / .914 | .559 / .907 | .781 / .874 |
| PFR | .338 / .512 | .799 / .609 | .864 / .867 | .919 / .641 |
| Sphere eversion | .395 / .395 | .591 / .679 | .509 / .728 | .875 / .691 |

## Table III (Tao's *Analysis I*, 545 core edges, nothing fit on Tao)

| Model | P | R | F1 | F2 | API cost |
|---|---|---|---|---|---|
| Lean Finder cosine (τ = 0.874) | 0.402 | 0.323 | 0.358 | 0.336 | – |
| Deterministic pipeline | 0.594 | 0.400 | 0.478 | 0.428 | – |
| Hybrid pipeline (Opus 5.5, band 0.90 / 0.05) | 0.732 | 0.451 | 0.559 | 0.489 | $5.54 |

The hybrid is best on all four metrics. Tao triage: 2 auto-accepted, 561 gray
candidates on 265 statements, 2,327 auto-rejected.

Not in the paper (exploratory): LLM judge on Tao, P .672 / R .739 / F1 .704 /
F2 .725, $11.33.

## Reproduce

```
.venv/bin/python hybrid_pipeline/nested_triage.py --fixed-band 0.90 0.05
.venv/bin/python hybrid_pipeline/run_nested_opus55.py --tag _fixed_0.90_0.05
.venv/bin/python hybrid_pipeline/tao_transfer.py prepare --band 0.90 0.05
.venv/bin/python hybrid_pipeline/tao_transfer.py run --band 0.90 0.05
.venv/bin/python hybrid_pipeline/tao_transfer.py score --band 0.90 0.05
```

Other rows as in `paper_table1_lopo_2026-10-04.md`. Hybrid outputs carry the
suffix `_fixed_0.90_0.05` in `hybrid_pipeline/data/`.
