# Label-free Gaussian-mixture results

No triplet, pairwise, or outcome labels were read by this experiment.

## Selected model

- representation: `multiview_relative`
- PCA dimension: 12 (81.0% variance retained)
- covariance: `full`
- components: 3
- BIC improvement over one Gaussian: 870.10
- ICL improvement over one Gaussian: 868.88
- group-held-out log-likelihood improvement per dimension: 0.1299
- leave-project-out improvement per dimension: 0.1451
- seed ARI: 0.952
- 80% NL-group-subsample ARI: 0.827
- project NMI: 0.1264
- all three one-Gaussian comparisons support a mixture: **True**

## What emerged

- component weights: [0.19, 0.498, 0.313]
- hard-assignment sizes: [45, 118, 74]
- mean maximum posterior: 1.000
- decisive assignments (posterior >= 0.8): 100.0%
- ambiguous assignments (posterior < 0.6): 0.0%
- groups containing multiple components: 41 / 90 (45.6%)

### Component 0

- weight=0.190, hard n=45, mean max posterior=0.998
- declaration kinds: {'def': 23, 'theorem': 22}
- topologies: {'dependency_chain': 36, 'disconnected_with_dependencies': 5, 'connected_dense_or_cyclic': 4}
- strongest features: [{'feature': 'rel_rank__dep_in_norm', 'mean_z': 1.9473224005400998}, {'feature': 'rel_z__dep_in_norm', 'mean_z': 1.5836251092099312}, {'feature': 'rel_z__dep_out_norm', 'mean_z': -1.3187347220363668}, {'feature': 'rel_z__fl_dep_project_log', 'mean_z': -0.7451050080104022}, {'feature': 'rel_z__ast_binders_log', 'mean_z': -0.6665298712199617}, {'feature': 'rel_z__ast_relations_log', 'mean_z': -0.6601158099283108}]
- medoid NL: Instantiating the suspension functor twice at time \(1\) yields two suspension-flow factor maps: the first ( ) is \emph{injective} --- the conjugacy stage, cat suspension \(\cong\) SFT\(_5\) suspension --- and the second ( ) is a genuine non-injective flow factor onto the two-symbol suspension with a \emph{strict} flow-entropy drop \(h(\zeta^{(2)}_1)\le\log 2 < \log\!\big((3+\sqrt5)/2\big) = h(\zeta^{\mathrm{cat}}_1)\). All three levels are alive, with the merged level bracketed in \([\log\lambda_+ - \log 2, \log 2]\) by \Cref{coarseAW_ksEntropyPartition_pos}.
- medoid FL: `/-- **Stage-1 suspension-flow factor map** (cat suspension → golden `SFT₅` suspension), the descent of the Adler–Weiss coding to the mapping-torus flows (unit roofs). -/ noncomputable def flowFactor1 : SuspensionSpace catTorusEquiv measurable_catRoof → SuspensionSpace biShiftEquiv (measurable_oneRoof (α₀ := Fin 5))`

### Component 1

- weight=0.498, hard n=118, mean max posterior=1.000
- declaration kinds: {'theorem': 109, 'def': 8, 'inductive': 1}
- topologies: {'no_internal_dependencies': 98, 'disconnected_with_dependencies': 20}
- strongest features: [{'feature': 'rel_rank__dep_in_norm', 'mean_z': -0.47157510878611497}, {'feature': 'rel_rank__dep_out_norm', 'mean_z': -0.4639811259629154}, {'feature': 'rel_rank__fl_dep_project_log', 'mean_z': -0.3510309798510179}, {'feature': 'rel_rank__ast_exists_log', 'mean_z': -0.20988774008055694}, {'feature': 'rel_rank__ast_foralls_log', 'mean_z': -0.18335384217962364}, {'feature': 'rel_rank__ast_logic_log', 'mean_z': -0.14675841538386342}]
- medoid NL: Each of the sets $\fL_1(k,n,j,l)$ and $\fL_3(k,n,j,l)$ is an antichain.
- medoid FL: `/-- Part of Lemma 5.5.4 -/ lemma antichain_L3 : IsAntichain (· ≤ ·) (𝔏₃ (X := X) k n j l) := isAntichain_maxLayer`

### Component 2

- weight=0.313, hard n=74, mean max posterior=1.000
- declaration kinds: {'theorem': 66, 'def': 8}
- topologies: {'dependency_chain': 42, 'no_internal_dependencies': 19, 'connected_dense_or_cyclic': 9, 'disconnected_with_dependencies': 4}
- strongest features: [{'feature': 'rel_rank__dep_out_norm', 'mean_z': 1.119926787541851}, {'feature': 'rel_z__dep_out_norm', 'mean_z': 0.9473551613480351}, {'feature': 'rel_z__dep_in_norm', 'mean_z': -0.8001352647945471}, {'feature': 'rel_rank__fl_dep_project_log', 'mean_z': 0.7660101709482848}, {'feature': 'rel_rank__ast_binders_log', 'mean_z': 0.48936802490712833}, {'feature': 'rel_rank__ast_foralls_log', 'mean_z': 0.48277848746857743}]
- medoid NL: Let $-S\le s_1\le s_2\le S$ and let $x_1,x_2\in X$. Define \varphi(y) := \overline{K_{s_1}(x_1, y)} K_{s_2}(x_2, y) \, . If $\varphi(y)\neq 0$, then y\in B(x_1, D^{s_1})\, . Moreover, we have with $\tau = 1/a$ \|\varphi\|_{C^\tau(B(x_1, 2 D^{s_1}))}\le \frac{2^{231 a^3}}{\mu(B(x_1, D^{s_1}))\mu(B(x_2, D^{s_2}))} \, .
- medoid FL: `/-- First part of Lemma 6.2.1 (eq. 6.2.2). -/ lemma mem_ball_of_correlation_ne_zero {s₁ s₂ : ℤ} {x₁ x₂ y : X} (hy : correlation s₁ s₂ x₁ x₂ y ≠ 0) : y ∈ ball x₁ (D ^ s₁) := by have hKs : Ks s₁ x₁ y ≠ 0 := by simp only [correlation, ne_eq, mul_eq_zero, map_eq_zero, not_or] at hy exact hy.1 rw [mem_ball, dist_comm] exact (dist_mem_Icc_of_Ks_ne_zero hKs).2.trans_lt (half_lt_self_iff.mpr (defaultD_pow_pos a s₁))`

## Strongest finite-GMM candidates

| representation | pca_dim | covariance | k | delta_bic_vs_k1 | delta_icl_vs_k1 | delta_cv_per_dim_vs_k1 | mean_leave_project_delta_vs_k1_per_dim | seed_ari | subsample_ari | project_nmi | mean_max_probability_refit | selection_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| multiview_relative | 12 | full | 3 | 870.0957 | 868.8767 | 0.1299 | 0.1451 | 0.9519 | 0.8268 | 0.1264 | 0.9995 | 0.8392 |
| multiview_relative | 12 | full | 2 | 854.1340 | 848.3968 | 0.1327 | 0.0420 | 1.0000 | 0.8865 | 0.1731 | 0.9958 | 0.7793 |
| multiview_relative | 8 | full | 3 | 265.5000 | 249.9384 | 0.0724 | 0.1593 | 0.9276 | 0.7555 | 0.1106 | 0.9914 | 0.7768 |
| multiview_relative | 12 | tied | 3 | 444.9262 | 444.6996 | 0.0626 | 0.0210 | 1.0000 | 0.9364 | 0.0342 | 0.9999 | 0.7063 |
| graph_lean | 4 | full | 3 | 292.7865 | 247.4086 | 0.1604 | 0.0060 | 0.8336 | 0.7385 | 0.1149 | 0.9515 | 0.7016 |
| graph_lean | 4 | tied | 6 | 264.5663 | 169.2791 | 0.1496 | 0.0115 | 0.8009 | 0.7668 | 0.1034 | 0.9175 | 0.6910 |
| graph_lean | 4 | diag | 4 | 155.5013 | 64.3822 | 0.0819 | 0.0441 | 0.9618 | 0.7072 | 0.1131 | 0.9252 | 0.6817 |
| graph_lean | 8 | diag | 6 | 629.6385 | 567.7311 | 0.1466 | 0.0257 | 0.7133 | 0.5989 | 0.1122 | 0.9638 | 0.6815 |
| graph_lean | 12 | tied | 6 | 1467.0812 | 1424.8199 | 0.2038 | -0.0269 | 0.8183 | 0.7181 | 0.1392 | 0.9655 | 0.6702 |
| multiview_relative | 12 | tied | 6 | 585.5072 | 583.0108 | 0.0877 | 0.0778 | 0.5513 | 0.6452 | 0.0567 | 0.9429 | 0.6697 |
| graph_lean | 8 | diag | 5 | 637.9723 | 603.7816 | 0.1336 | 0.0361 | 0.6535 | 0.5419 | 0.1417 | 0.9754 | 0.6692 |
| multiview_relative | 8 | tied | 3 | 218.3620 | 216.9420 | 0.0437 | 0.0733 | 1.0000 | 0.4519 | 0.0366 | 0.9991 | 0.6574 |

## Bayesian-GMM component counts

| pca_dim | covariance | mean_effective | min_effective | max_effective | mean_seed_ari |
| --- | --- | --- | --- | --- | --- |
| 4 | diag | 6.9583 | 6.8333 | 7.0000 | 0.6554 |
| 4 | full | 6.7083 | 6.6667 | 6.8333 | 0.6562 |
| 8 | diag | 1.2083 | 1.0000 | 1.8333 | 0.4686 |
| 8 | full | 7.7083 | 7.6667 | 7.8333 | 0.8393 |
| 12 | diag | 1.2083 | 1.1667 | 1.3333 | 0.2345 |
| 12 | full | 8.0000 | 8.0000 | 8.0000 | 0.8925 |

## Interpretation rule

A component is not yet a semantic case. The defensible claim is limited to whether a reproducible, project-generalizing density mixture exists in the engineered representation. Component meanings must be checked against source examples or later behavioral labels.