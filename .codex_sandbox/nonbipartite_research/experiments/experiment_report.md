# Low-data metric-learning experiment report

## Run summary

- Built 88 audited feature columns in seven blocks for 949 pairs.
- Unsupervised experiments used the 237 hard pairs in 90 NL groups.
- Evaluated 35 representation/k combinations with group subsampling, prediction strength, cross-algorithm agreement, and project transfer.
- Legacy metric learning used 42 usable triplets and 16 component-disjoint repeated splits.
- Generated 60 active constraints: {'likely_same': 20, 'boundary_uncertain': 20, 'likely_different': 20}.

## Selected unsupervised candidate

Representation `multiview_relative`, k=2, selected by a preregistered descriptive score.

- silhouette: 0.162
- prediction strength: 0.656
- group-subsample ARI: 0.821
- cross-algorithm ARI: 0.655
- leave-one-project clustering ARI: 0.345
- project NMI: 0.002
- group-size NMI: 0.006
- topology NMI: 0.013

These are structural diagnostics, not semantic validation. A stable cluster becomes a research case only after behavioral constraints or outcome labels confirm it.

Within-group role structure:

- higher-relative-signal cluster: 0
- mixed-role NL groups: 68 / 90 (75.6%)
- mixed groups with exactly one higher-signal candidate: 59
- higher-signal candidates per mixed group: {'1': 59, '2': 8, '5': 1}

Cluster profiles:

- cluster 0: n=80; projects={'ergodic-theory': 40, 'metriclearning': 36, 'brownian-motion': 4}; topologies={'dependency_chain': 35, 'no_internal_dependencies': 31, 'disconnected_with_dependencies': 10, 'connected_dense_or_cyclic': 4}; kinds={'theorem': 75, 'def': 5}; medoid=5:c05ee139-0864-4e7d-bf75-6cf33431adcc:6922037025314985269
  strongest signals: [{'feature': 'rel_rank__ast_depth', 'mean_z': 0.8964487672333483}, {'feature': 'rel_z__length_logratio_rule', 'mean_z': 0.8960190423464487}, {'feature': 'rel_rank__ast_nodes_log', 'mean_z': 0.8923355809877915}, {'feature': 'rel_rank__length_logratio_rule', 'mean_z': 0.8916386626929441}, {'feature': 'rel_rank__c_NL_to_FL', 'mean_z': 0.8828048795231378}]
- cluster 1: n=157; projects={'ergodic-theory': 68, 'metriclearning': 64, 'brownian-motion': 25}; topologies={'no_internal_dependencies': 86, 'dependency_chain': 43, 'disconnected_with_dependencies': 19, 'connected_dense_or_cyclic': 9}; kinds={'theorem': 122, 'def': 34, 'inductive': 1}; medoid=5:603de6b1-e429-42d8-8f36-6e49003e70a0:6917533425687605429
  strongest signals: [{'feature': 'rel_rank__ast_depth', 'mean_z': -0.4567891807558462}, {'feature': 'rel_z__length_logratio_rule', 'mean_z': -0.45657021266061065}, {'feature': 'rel_rank__ast_nodes_log', 'mean_z': -0.45469328967530814}, {'feature': 'rel_rank__length_logratio_rule', 'mean_z': -0.4543381720728374}, {'feature': 'rel_rank__c_NL_to_FL', 'mean_z': -0.44983688128567606}]

## Legacy-constraint metric benchmark

Best mean held-out result: `euclidean` on `legacy_reduced` = 81.8% +/- 11.8% across 16 splits.

| representation | method | mean_accuracy | std_accuracy | mean_margin | successful_splits |
| --- | --- | --- | --- | --- | --- |
| legacy_reduced | euclidean | 0.818 | 0.118 | 0.808 | 16 |
| legacy_reduced | euclidean_PCA11 | 0.818 | 0.118 | 0.808 | 16 |
| legacy_reduced | shrinkage_mahalanobis | 0.773 | 0.131 | 0.754 | 16 |
| legacy_reduced | regularized_diagonal | 0.749 | 0.120 | 0.544 | 16 |
| legacy_reduced | ITML | 0.665 | 0.156 | 0.281 | 16 |
| legacy_reduced | ITML_PCA11 | 0.665 | 0.156 | 0.281 | 16 |
| legacy_reduced | SCML_bounded_basis | 0.647 | 0.123 | 4.654 | 16 |
| legacy_reduced | SCML_PCA11 | 0.588 | 0.160 | 5.662 | 16 |
| multiview_hybrid | ITML_PCA12 | 0.733 | 0.113 | 0.572 | 16 |
| multiview_hybrid | euclidean_PCA12 | 0.696 | 0.135 | 1.627 | 16 |
| multiview_hybrid | SCML_PCA12 | 0.687 | 0.111 | 2.581 | 16 |
| multiview_hybrid | regularized_diagonal | 0.687 | 0.149 | 2.352 | 16 |
| multiview_hybrid | shrinkage_mahalanobis | 0.656 | 0.137 | 1.921 | 16 |
| multiview_hybrid | euclidean | 0.641 | 0.109 | 2.194 | 16 |
| multiview_hybrid | ITML | 0.641 | 0.115 | 1.304 | 16 |
| multiview_hybrid | SCML_bounded_basis | NA | NA | NA | 0 |

Because the legacy question was generic similarity, this experiment diagnoses metric estimators; it does not validate resolution-case semantics.

## Immediate next action

Label the active queue with `same`, `different`, or `uncertain` according to resolution behavior. Refit ITML and the regularized diagonal metric at 10/25/50/100 constraints, then test whether behavioral supervision improves held-out project retrieval and cluster routing.

## Representative medoids

### Cluster 0

- metriclearning / no_internal_dependencies
- NL: Let $0<r<1$. Let $N$ be the smallest integer larger than $\frac 1r$. There is a $2\pi$-periodic continuous function ${L'}$ on $\R$ that satisfies for all $0\le x\le 2\pi$ and all $2\pi$-periodic bounded measurable functions $f$ on $\R$ L_Nf(x)=\frac 1{2\pi}\int_{0}^{2\pi}f(y) {L'}(x-y)\, dy\,. Moreover, for all $-\pi \le x \le \pi$, \left|L'(x)-\mathbf{1}_{\{y:\, r<|y|<1\}} \kappa(x)\right|\le 12 k_r(x)\, .
- FL: `/-- Lemma 11.3.5, part 3. -/ lemma approxHilbertTransform_eq_dirichletApprox {f : ℝ → ℂ} (hf : MemLp f ∞ volume) {n : ℕ} {x : ℝ} : approxHilbertTransform n f x = (2 * π)⁻¹ * ∫ y in (0)..2 * π, f y * dirichletApprox n (x - y) := by simp only [approxHilbertTransform, Finset.mul_sum, mul_inv_rev, ofReal_mul, ofReal_inv, ofReal_ofNat, dirichletApprox, ofReal_sub] rw [intervalIntegral.integral_finsetSum]; swap · intro i hi apply IntervalIntegrable.mul_continuousOn ?_ (by fun_prop) rw [intervalIntegrable_iff_integrableOn_Ioc_of_le (by simp [Real.pi_nonneg])] exact (hf.restrict _).integrable le_top simp only [Finset.mul_sum] congr with i simp on ...`

### Cluster 1

- ergodic-theory / no_internal_dependencies
- NL: For each \(j\in n_B\), the \emph{right block-inclusion operator} \(E_j\in\Matrix_{n_A,\,n_A\times n_B}(\C)\) is the co-isometry onto the \(A\)-factor picking out the \(j\)-th \(B\)-slice, \[ (E_j)_{a,\,(a',j')} \;=\; [\,(a',j') = (a,j)\,]. \] The \emph{left block-inclusion operator} \(F_i\in\Matrix_{n_B,\,n_A\times n_B}(\C)\), \((F_i)_{b,\,(i',b')} = [\,(i',b') = (i,b)\,]\), is defined symmetrically for the \(A\)-factor.
- FL: `/-- Explicit block-inclusion Kraus matrix `E j : nA → (nA × nB)`, `E j a p = [p = (a,j)]`. -/ def krausInclusionRight (j : nB) : Matrix nA (nA × nB) ℂ`
