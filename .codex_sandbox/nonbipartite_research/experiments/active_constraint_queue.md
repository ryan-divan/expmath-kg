# Active behavioral-constraint queue

Label each item `same`, `different`, or `uncertain` in the CSV. The question is whether the two NL--FL pairs require the same resolution behavior, not whether their mathematics is topically similar. Acquisition types are model proposals, not labels.

## 1. likely_same

A (brownian-motion, dependency_chain): **NL** We say that a set $s$ of a measurable space $\mathcal{X}$ is measurably analytic for a measurable space $\mathcal{K}$ if it is the projection of a measurable set of $\mathcal{X} \times \mathcal{K}$. We say that $s$ is measurably analytic if it is measurably analytic for $\mathbb{R}$.  
**FL** `/-- A set `s` of a measurable space `𝓧` is measurably analytic if it is the projection of a measurable set of `𝓧 × ℝ`. -/ def IsMeasurableAnalytic [MeasurableSpace 𝓧] (s : Set 𝓧) : Prop`

B (ergodic-theory, dependency_chain): **NL** The \(1\)-block source merge \(\operatorname{mergeSrc} : (\operatorname{Fin} 5)^{\Z}\to(\operatorname{Fin} 2)^{\Z}\), \(y\mapsto(k\mapsto\operatorname{src}(y\,k))\), composed with the coding is the coarse itinerary \(\operatorname{coarseSymb}\); its image two-symbol system has entropy \(= h(\operatorname{catTorus}, \operatorname{coarseAWPartition})\le\log 2 < \log\lambda_+\) ( for the exact value): a genuine lumping with a strict entropy drop.  
**FL** `/-- **The merged system sits strictly below the cat-map entropy.** `h(merged) = h(catTorus, coarseAWPartition) ≤ log 2 < log((3 + √5)/2) = h(catTorus)`. -/ theorem ksEntropy_mapCoarseSymb_le : Entropy.ksEntropy measurePreserving_biShiftEquiv_mapCoarseSymb ≤ ((Real.log 2 : ℝ) : EReal)`

Label: ________

## 2. likely_same

A (metriclearning, no_internal_dependencies): **NL** For each $1 \le j \le 2^n$ and each bounded $g$ supported on $G$ we have \left\| T_{\mathfrak{R}_j}^*g \right\|_2 \le 2^{182a^3} 2^{-n/2} \|g\|_2 and \left\| \mathbf{1}_F T_{\mathfrak{R}_j}^*g \right\|_2 \le 2^{283a^3} 2^{-n/2} \dens_2(\bigcup_{\fu\in \fU}\fT(\fu))^{1/2} \|g\|_2\,.  
**FL** `lemma row_bound (hg : BoundedCompactSupport g) (h2g : support g ⊆ G) : eLpNorm (adjointCarlesonRowSum t j g) 2 volume ≤ C7_7_2_1 a n * eLpNorm g 2 volume := by rw [← indicator_univ (t.adjointCarlesonRowSum j g)] refine row_bound_common hg MeasurableSet.univ fun u mu ↦ ?_ rw [indicator_univ] calc _ ≤ C7_3_1_1 a * dens₁ (t u) ^ (2 : ℝ)⁻¹ * eLpNorm ((𝓘 u : Set X).indicator g) 2 := by apply adjoint_tree_estimate (hg.indicator coeGrid_measurable) · rw [support_indicator]; exact inter_subset_right ...`

B (ergodic-theory, no_internal_dependencies): **NL** The left shift is \(2\)-Lipschitz for the \(\texttt{PiNat}\) ultrametric ( ), hence continuous; the full shift over a finite discrete alphabet is compact by Tychonoff.  
**FL** `/-- The `PiNat` metric on the shift is an ultrametric. -/ instance instIsUltrametricDist_shift : IsUltrametricDist (Shift α₀)`

Label: ________

## 3. likely_same

A (brownian-motion, no_internal_dependencies): **NL** Let $T$ be a time domain and let $\sigma, \tau$ be functions $\Omega \to T \cup \{\infty\}$. We define [\![\sigma, \tau]\!] &= \{(t, \omega) \in T \times \Omega \mid \sigma(\omega) \le t \le \tau(\omega)\} \:, \\ [\![\sigma, \tau[\![ &= \{(t, \omega) \in T \times \Omega \mid \sigma(\omega) \le t < \tau(\omega)\} \:, \\ ]\!]\sigma, \tau]\!] &= \{(t, \omega) \in T \times \Omega \mid \sigma(\omega) < t \le \tau(\omega)\} \:, \\ ]\!]\sigma, \tau[\![ &= \{(t, \omega) \in T \times \Omega \mid \sig ...  
**FL** `/-- The closed stochastic interval `[[σ, τ]] = {(t, ω) | σ ω ≤ t ≤ τ ω}`. -/ def stochIcc (σ τ : Ω → WithTop ι) : Set (ι × Ω)`

B (metriclearning, no_internal_dependencies): **NL** Let $f:X\to\C$ be a bounded measurable function supported on a set of finite measure. Let $x\in X$ and $R>0$. Then, for all $\epsilon>0$, there exists some $\delta>0$ such that \left| \int_{R<\rho(x,y)<R+\delta} K(x,y) f(y) \, d\mu(y) \right| \le \epsilon and \left| \int_{R-\delta<\rho(x,y)<R} K(x,y) f(y) \, d\mu(y) \right| \le \epsilon \,.  
**FL** `/-- Part of Lemma 10.1.7, reformulated. -/ theorem small_annulus_right {g : X → ℂ} (hg : BoundedFiniteSupport g) {R₁ R₂ : ℝ} (hR₁ : 0 < R₁) : ContinuousWithinAt (fun R₂ ↦ ∫ y in Annulus.oo x R₁ R₂, K x y * g y) (Ioo R₁ R₂) R₁ := by by_cases hR1R2 : R₁ < R₂ case neg => rw [Ioo_eq_empty hR1R2, ContinuousWithinAt, nhdsWithin_empty]; exact Filter.tendsto_bot conv => arg 1; intro R; rw [← integral_indicator (by measurability)] obtain ⟨B, hB⟩ := czOperator_bound (K := K) (r := R₁) hg hR₁ x rw [ae_ ...`

Label: ________

## 4. likely_same

A (brownian-motion, no_internal_dependencies): **NL** Let $X : I \rightarrow \Omega \rightarrow \mathbb{R}$ be a non-negative sub-martingale with $I$ countable. Then for every $M \in I,\lambda > 0$ and $p>1$ we have P\left( \sup_{i\in I, i\leq M}X_i\geq\lambda \right) \le \frac{\mathbb{E}\left[X_M \mathbb{I}_{\sup_{i \le M}X_i \ge \lambda}\right]}{\lambda} \le \frac{\mathbb{E}[X_M]}{\lambda} \: .  
**FL** `/-- Doob's maximal inequality implies that the supremum process of a nonnegative submartingale is a.s. bounded. -/ theorem _root_.MeasureTheory.Submartingale.ae_bddAbove_Iic (hsub : Submartingale Y 𝓕 P) (hnonneg : 0 ≤ Y) (n : ι) : ∀ᵐ ω ∂P, BddAbove ((fun i ↦ Y i ω) '' Set.Iic n)`

B (ergodic-theory, no_internal_dependencies): **NL** Each block inclusion is a co-isometry onto its factor: for every \(j\), \(E_j E_j^{*} = 1\) on \(\C^{n_A}\), and symmetrically \(F_i F_i^{*} = 1\) on \(\C^{n_B}\) .  
**FL** `/-- Each block-inclusion `Eᵢ` is a co-isometry: `Eᵢ Eᵢᴴ = 1` on the `B` factor. -/ theorem krausInclusionLeft_mul_conjTranspose (i : nA) : krausInclusionLeft i * (krausInclusionLeft i)ᴴ = (1 : Matrix nB nB ℂ)`

Label: ________

## 5. likely_same

A (metriclearning, no_internal_dependencies): **NL** We have that $$ \scI(\fu_1) = \dot{\bigcup_{J \in \mathcal{J}'}} J\,. $$  
**FL** `/-- Part of Lemma 7.5.1. -/ lemma pairwiseDisjoint_𝓙₅ : (𝓙₅ t u₁ u₂).PairwiseDisjoint (fun I ↦ (I : Set X)) := by have ss : (𝓙 (t.𝔖₀ u₁ u₂) ∩ Iic (𝓘 u₁)) ⊆ 𝓙 (t.𝔖₀ u₁ u₂) := inter_subset_left exact PairwiseDisjoint.subset (pairwiseDisjoint_𝓙 (𝔖 := 𝔖₀ t u₁ u₂)) ss`

B (ergodic-theory, no_internal_dependencies): **NL** The left shift is \(2\)-Lipschitz for the \(\texttt{PiNat}\) ultrametric ( ), hence continuous; the full shift over a finite discrete alphabet is compact by Tychonoff.  
**FL** `/-- The `PiNat` metric on the shift is an ultrametric. -/ instance instIsUltrametricDist_shift : IsUltrametricDist (Shift α₀)`

Label: ________

## 6. likely_same

A (metriclearning, no_internal_dependencies): **NL** For each $1 \le j \le 2^n$ and each bounded $g$ supported on $G$ we have \left\| T_{\mathfrak{R}_j}^*g \right\|_2 \le 2^{182a^3} 2^{-n/2} \|g\|_2 and \left\| \mathbf{1}_F T_{\mathfrak{R}_j}^*g \right\|_2 \le 2^{283a^3} 2^{-n/2} \dens_2(\bigcup_{\fu\in \fU}\fT(\fu))^{1/2} \|g\|_2\,.  
**FL** `lemma row_bound (hg : BoundedCompactSupport g) (h2g : support g ⊆ G) : eLpNorm (adjointCarlesonRowSum t j g) 2 volume ≤ C7_7_2_1 a n * eLpNorm g 2 volume := by rw [← indicator_univ (t.adjointCarlesonRowSum j g)] refine row_bound_common hg MeasurableSet.univ fun u mu ↦ ?_ rw [indicator_univ] calc _ ≤ C7_3_1_1 a * dens₁ (t u) ^ (2 : ℝ)⁻¹ * eLpNorm ((𝓘 u : Set X).indicator g) 2 := by apply adjoint_tree_estimate (hg.indicator coeGrid_measurable) · rw [support_indicator]; exact inter_subset_right ...`

B (ergodic-theory, no_internal_dependencies): **NL** For a measurable a.e.\ transfer function of an \(r\)-Hölder \(\varphi\) over the two-sided Bernoulli measure, and for a.e.\ \emph{stable} pair (two pasts, one shared future) the values of \(u\) differ by at most \(C\theta/(1-\theta)\); symmetrically for a.e.\ \emph{unstable} pair (two futures, one shared past), .  
**FL** `/-- **Stable oscillation of the transfer function.** If `φ` is `r`-Hölder and `u` is a measurable a.e. transfer function for `φ` over `bernZ ν`, then for a.e. stable pair (two pasts, one shared future) the values of `u` differ by at most `C·θ/(1−θ)`. Lusin + reverse Fatou + the deterministic common-returns lemma; no ergodic theorem, no boundedness of `u`. -/ theorem stable_pair_osc {C r : ℝ≥0} {φ u : BiShift α₀ → ℝ} (hφ : HolderWith C r φ) (hr : 0 < r) (hu : Measurable u) (hae : IsAeCobounda ...`

Label: ________

## 7. likely_same

A (brownian-motion, no_internal_dependencies): **NL** Let $X : I \rightarrow \Omega \rightarrow \mathbb{R}$ be a non-negative sub-martingale with $I$ countable. Then for every $M \in I,\lambda > 0$ and $p>1$ we have P\left( \sup_{i\in I, i\leq M}X_i\geq\lambda \right) \le \frac{\mathbb{E}\left[X_M \mathbb{I}_{\sup_{i \le M}X_i \ge \lambda}\right]}{\lambda} \le \frac{\mathbb{E}[X_M]}{\lambda} \: .  
**FL** `/-- Doob's maximal inequality implies that the supremum process of a nonnegative submartingale is a.s. bounded. -/ theorem _root_.MeasureTheory.Submartingale.ae_bddAbove_Iic (hsub : Submartingale Y 𝓕 P) (hnonneg : 0 ≤ Y) (n : ι) : ∀ᵐ ω ∂P, BddAbove ((fun i ↦ Y i ω) '' Set.Iic n)`

B (metriclearning, no_internal_dependencies): **NL** Assume that \eqref{two-sided-Hr-bound-assumption} holds. Let $0<r\le R$ and $x\in X$. Let $g:X\to\C$ be a bounded measurable function supported on a set of finite measure. Then the measure $|F_1|$ of the set $F_1$ of all $x'\in B(x,\frac {R} 4)$ such that |T_rg(x')|> 4 M(T_rg)(x) is less than or equal to $\mu(B(x,\frac{R}{4}))/4$. Moreover, the measure $|F_2|$ of the set $F_2$ of all $x'\in B(x,\frac {R} 4)$ such that |T_r(g\mathbf{1}_{B(x,\frac {R} 2)})(x')| > 2^{a^3 + 20a + 2} Mg(x) is les ...  
**FL** `/-- Part 1 of Lemma 10.1.4 about `F₁`. -/ theorem cotlar_set_F₁ (hr : 0 < r) (hR : r ≤ R) {g : X → ℂ} (hg : BoundedFiniteSupport g) : volume.restrict (ball x (R / 4)) {x' | 4 * globalMaximalFunction volume 1 (czOperator K r g) x < ‖czOperator K r g x'‖ₑ } ≤ volume (ball x (R / 4)) / 4 := by let MTrgx := globalMaximalFunction volume 1 (czOperator K r g) x by_cases hMzero : MTrgx = 0 · apply le_of_eq_of_le _ zero_le rw [measure_eq_zero_iff_ae_notMem] have czzero := globalMaximalFunction_zero_e ...`

Label: ________

## 8. likely_same

A (metriclearning, no_internal_dependencies): **NL** Assume that \eqref{two-sided-Hr-bound-assumption} holds. Let $0<r\le R$ and $x\in X$. Let $g:X\to\C$ be a bounded measurable function supported on a set of finite measure. Then the measure $|F_1|$ of the set $F_1$ of all $x'\in B(x,\frac {R} 4)$ such that |T_rg(x')|> 4 M(T_rg)(x) is less than or equal to $\mu(B(x,\frac{R}{4}))/4$. Moreover, the measure $|F_2|$ of the set $F_2$ of all $x'\in B(x,\frac {R} 4)$ such that |T_r(g\mathbf{1}_{B(x,\frac {R} 2)})(x')| > 2^{a^3 + 20a + 2} Mg(x) is les ...  
**FL** `/-- Part 1 of Lemma 10.1.4 about `F₁`. -/ theorem cotlar_set_F₁ (hr : 0 < r) (hR : r ≤ R) {g : X → ℂ} (hg : BoundedFiniteSupport g) : volume.restrict (ball x (R / 4)) {x' | 4 * globalMaximalFunction volume 1 (czOperator K r g) x < ‖czOperator K r g x'‖ₑ } ≤ volume (ball x (R / 4)) / 4 := by let MTrgx := globalMaximalFunction volume 1 (czOperator K r g) x by_cases hMzero : MTrgx = 0 · apply le_of_eq_of_le _ zero_le rw [measure_eq_zero_iff_ae_notMem] have czzero := globalMaximalFunction_zero_e ...`

B (ergodic-theory, no_internal_dependencies): **NL** Both partial traces are genuine sums of Kraus conjugations: \[ \Tr_B M \;=\; \sum_{j\in n_B} E_j\,M\,E_j^{*}, \qquad \Tr_A M \;=\; \sum_{i\in n_A} F_i\,M\,F_i^{*}. \] The left analogue is \texttt{partialTraceLeft\_eq\_kraus}.  
**FL** `/-- Literal explicit-Kraus form of the left partial trace. -/ theorem partialTraceLeft_eq_kraus (M : Matrix (nA × nB) (nA × nB) ℂ) : partialTraceLeft M = ∑ i : nA, krausInclusionLeft i * M * (krausInclusionLeft i)ᴴ`

Label: ________

## 9. likely_same

A (metriclearning, no_internal_dependencies): **NL** We have that $$ \scI(\fu_1) = \dot{\bigcup_{J \in \mathcal{J}'}} J\,. $$  
**FL** `/-- Part of Lemma 7.5.1. -/ lemma pairwiseDisjoint_𝓙₅ : (𝓙₅ t u₁ u₂).PairwiseDisjoint (fun I ↦ (I : Set X)) := by have ss : (𝓙 (t.𝔖₀ u₁ u₂) ∩ Iic (𝓘 u₁)) ⊆ 𝓙 (t.𝔖₀ u₁ u₂) := inter_subset_left exact PairwiseDisjoint.subset (pairwiseDisjoint_𝓙 (𝔖 := 𝔖₀ t u₁ u₂)) ss`

B (ergodic-theory, no_internal_dependencies): **NL** For a measurable a.e.\ transfer function of an \(r\)-Hölder \(\varphi\) over the two-sided Bernoulli measure, and for a.e.\ \emph{stable} pair (two pasts, one shared future) the values of \(u\) differ by at most \(C\theta/(1-\theta)\); symmetrically for a.e.\ \emph{unstable} pair (two futures, one shared past), .  
**FL** `/-- **Stable oscillation of the transfer function.** If `φ` is `r`-Hölder and `u` is a measurable a.e. transfer function for `φ` over `bernZ ν`, then for a.e. stable pair (two pasts, one shared future) the values of `u` differ by at most `C·θ/(1−θ)`. Lusin + reverse Fatou + the deterministic common-returns lemma; no ergodic theorem, no boundedness of `u`. -/ theorem stable_pair_osc {C r : ℝ≥0} {φ u : BiShift α₀ → ℝ} (hφ : HolderWith C r φ) (hr : 0 < r) (hu : Measurable u) (hae : IsAeCobounda ...`

Label: ________

## 10. likely_same

A (brownian-motion, no_internal_dependencies): **NL** The elementary stochastic integrals $\bullet_B$, $\bullet_L$ and $\bullet_{\mathbb{R}}$ are linear in both arguments.  
**FL** `@[simp] lemma integral_add_right (V : SimpleProcess E 𝓕) (X Y : ι → Ω → F) : integral B V (X + Y) = integral B V X + integral B V Y`

B (ergodic-theory, no_internal_dependencies): **NL** For each \(j\in n_B\), the \emph{right block-inclusion operator} \(E_j\in\Matrix_{n_A,\,n_A\times n_B}(\C)\) is the co-isometry onto the \(A\)-factor picking out the \(j\)-th \(B\)-slice, \[ (E_j)_{a,\,(a',j')} \;=\; [\,(a',j') = (a,j)\,]. \] The \emph{left block-inclusion operator} \(F_i\in\Matrix_{n_B,\,n_A\times n_B}(\C)\), \((F_i)_{b,\,(i',b')} = [\,(i',b') = (i,b)\,]\), is defined symmetrically for the \(A\)-factor.  
**FL** `/-- Explicit block-inclusion Kraus matrix `E j : nA → (nA × nB)`, `E j a p = [p = (a,j)]`. -/ def krausInclusionRight (j : nB) : Matrix nA (nA × nB) ℂ`

Label: ________

## 11. likely_same

A (metriclearning, no_internal_dependencies): **NL** Let $f:X\to\C$ be a bounded measurable function supported on a set of finite measure. Let $x\in X$ and $R>0$. Then, for all $\epsilon>0$, there exists some $\delta>0$ such that \left| \int_{R<\rho(x,y)<R+\delta} K(x,y) f(y) \, d\mu(y) \right| \le \epsilon and \left| \int_{R-\delta<\rho(x,y)<R} K(x,y) f(y) \, d\mu(y) \right| \le \epsilon \,.  
**FL** `/-- Part of Lemma 10.1.7, reformulated. -/ theorem small_annulus_right {g : X → ℂ} (hg : BoundedFiniteSupport g) {R₁ R₂ : ℝ} (hR₁ : 0 < R₁) : ContinuousWithinAt (fun R₂ ↦ ∫ y in Annulus.oo x R₁ R₂, K x y * g y) (Ioo R₁ R₂) R₁ := by by_cases hR1R2 : R₁ < R₂ case neg => rw [Ioo_eq_empty hR1R2, ContinuousWithinAt, nhdsWithin_empty]; exact Filter.tendsto_bot conv => arg 1; intro R; rw [← integral_indicator (by measurability)] obtain ⟨B, hB⟩ := czOperator_bound (K := K) (r := R₁) hg hR₁ x rw [ae_ ...`

B (ergodic-theory, no_internal_dependencies): **NL** The block inclusions satisfy the Kraus completeness / trace-preservation relation on the full \(A\otimes B\) space, \[ \sum_{j\in n_B} E_j^{*}E_j \;=\; 1, \qquad \sum_{i\in n_A} F_i^{*}F_i \;=\; 1. \] The left analogue is \texttt{sum\_conjTranspose\_mul\_krausInclusionLeft}.  
**FL** `/-- Completeness / trace-preservation relation: `∑ⱼ Eⱼᴴ Eⱼ = 1` on the full `A ⊗ B` space. -/ theorem sum_conjTranspose_mul_krausInclusionRight : ∑ j : nB, (krausInclusionRight j)ᴴ * krausInclusionRight j = (1 : Matrix (nA × nB) (nA × nB) ℂ)`

Label: ________

## 12. likely_same

A (metriclearning, no_internal_dependencies): **NL** Each of the sets $\fL_1(k,n,j,l)$ and $\fL_3(k,n,j,l)$ is an antichain.  
**FL** `/-- Part of Lemma 5.5.4 -/ lemma antichain_L3 : IsAntichain (· ≤ ·) (𝔏₃ (X := X) k n j l) := isAntichain_maxLayer`

B (ergodic-theory, no_internal_dependencies): **NL** For each \(j\in n_B\), the \emph{right block-inclusion operator} \(E_j\in\Matrix_{n_A,\,n_A\times n_B}(\C)\) is the co-isometry onto the \(A\)-factor picking out the \(j\)-th \(B\)-slice, \[ (E_j)_{a,\,(a',j')} \;=\; [\,(a',j') = (a,j)\,]. \] The \emph{left block-inclusion operator} \(F_i\in\Matrix_{n_B,\,n_A\times n_B}(\C)\), \((F_i)_{b,\,(i',b')} = [\,(i',b') = (i,b)\,]\), is defined symmetrically for the \(A\)-factor.  
**FL** `/-- Explicit block-inclusion Kraus matrix `E i : nB → (nA × nB)`, `E i b p = [p = (i,b)]`. -/ def krausInclusionLeft (i : nA) : Matrix nB (nA × nB) ℂ`

Label: ________

## 13. likely_same

A (brownian-motion, no_internal_dependencies): **NL** Let $T$ be a time domain and let $\sigma, \tau$ be functions $\Omega \to T \cup \{\infty\}$. We define [\![\sigma, \tau]\!] &= \{(t, \omega) \in T \times \Omega \mid \sigma(\omega) \le t \le \tau(\omega)\} \:, \\ [\![\sigma, \tau[\![ &= \{(t, \omega) \in T \times \Omega \mid \sigma(\omega) \le t < \tau(\omega)\} \:, \\ ]\!]\sigma, \tau]\!] &= \{(t, \omega) \in T \times \Omega \mid \sigma(\omega) < t \le \tau(\omega)\} \:, \\ ]\!]\sigma, \tau[\![ &= \{(t, \omega) \in T \times \Omega \mid \sig ...  
**FL** `/-- The open stochastic interval `]]σ, τ[[ = {(t, ω) | σ ω < t < τ ω}`. -/ def stochIoo (σ τ : Ω → WithTop ι) : Set (ι × Ω)`

B (ergodic-theory, no_internal_dependencies): **NL** Each block inclusion is a co-isometry onto its factor: for every \(j\), \(E_j E_j^{*} = 1\) on \(\C^{n_A}\), and symmetrically \(F_i F_i^{*} = 1\) on \(\C^{n_B}\) .  
**FL** `/-- Each block-inclusion `Eⱼ` is a co-isometry: `Eⱼ Eⱼᴴ = 1` on the `A` factor. -/ theorem krausInclusionRight_mul_conjTranspose (j : nB) : krausInclusionRight j * (krausInclusionRight j)ᴴ = (1 : Matrix nA nA ℂ)`

Label: ________

## 14. likely_same

A (metriclearning, no_internal_dependencies): **NL** For all bounded $g$ supported on $G$ we have that $$ \left\| \sum_{\fp \in \fT(\fu)} T_{\fp}^* g\right\|_2 \le 2^{181a^3} \dens_1(\fT(\fu))^{1/2} \|g\|_2\,, $$ $$ \left\| \mathbf{1}_F \sum_{\fp \in \fT(\fu)} T_{\fp}^* g\right\|_2 \le 2^{282a^3} \dens_1(\fT(\fu))^{1/2} \dens_2(\fT(\fu))^{1/2} \|g\|_2\,. $$  
**FL** `/-- Part 2 of Lemma 7.4.2. -/ lemma indicator_adjoint_tree_estimate (hg : BoundedCompactSupport g) (h2g : support g ⊆ G) (hu : u ∈ t) : eLpNorm (F.indicator (adjointCarlesonSum (t u) g)) 2 ≤ C7_3_1_2 a * dens₁ (t u) ^ (2 : ℝ)⁻¹ * dens₂ (t u) ^ (2 : ℝ)⁻¹ * eLpNorm g 2 := by by_cases h : eLpNorm (F.indicator (adjointCarlesonSum (t u) g)) 2 = 0 · rw [h]; exact zero_le have bcs : BoundedCompactSupport (F.indicator (adjointCarlesonSum (t u) g)) := hg.adjointCarlesonSum.indicator measurableSet_F r ...`

B (ergodic-theory, no_internal_dependencies): **NL** The left shift is \(2\)-Lipschitz for the \(\texttt{PiNat}\) ultrametric ( ), hence continuous; the full shift over a finite discrete alphabet is compact by Tychonoff.  
**FL** `/-- The left shift is `2`-Lipschitz for the `PiNat` ultrametric. If `x, y` first differ at index `k` then `shiftMap x, shiftMap y` first differ at index `≥ k - 1`, so their distance grows by at most the factor `2`. The constant `2` is *tight*: with `x = (0,1,0,0,…)`, `y = (0,0,0,0,…)` one has `dist x y = 1/2` but `dist (shiftMap x) (shiftMap y) = 1`. -/ theorem lipschitzWith_two_shiftMap : LipschitzWith 2 (shiftMap (α₀ := α₀))`

Label: ________

## 15. likely_same

A (metriclearning, no_internal_dependencies): **NL** Each of the sets $\fL_1(k,n,j,l)$ and $\fL_3(k,n,j,l)$ is an antichain.  
**FL** `/-- Part of Lemma 5.5.4 -/ lemma antichain_L3 : IsAntichain (· ≤ ·) (𝔏₃ (X := X) k n j l) := isAntichain_maxLayer`

B (ergodic-theory, no_internal_dependencies): **NL** The block inclusions satisfy the Kraus completeness / trace-preservation relation on the full \(A\otimes B\) space, \[ \sum_{j\in n_B} E_j^{*}E_j \;=\; 1, \qquad \sum_{i\in n_A} F_i^{*}F_i \;=\; 1. \] The left analogue is \texttt{sum\_conjTranspose\_mul\_krausInclusionLeft}.  
**FL** `/-- Completeness / trace-preservation relation: `∑ⱼ Eⱼᴴ Eⱼ = 1` on the full `A ⊗ B` space. -/ theorem sum_conjTranspose_mul_krausInclusionRight : ∑ j : nB, (krausInclusionRight j)ᴴ * krausInclusionRight j = (1 : Matrix (nA × nB) (nA × nB) ℂ)`

Label: ________

## 16. likely_same

A (metriclearning, no_internal_dependencies): **NL** The following implications hold for all $\fq, \fq' \in \fP$: % Note: some fixes were suggested by Georges Gonthier % Note: we basically use {eq-sc1} in chapter 6. Mention this. \fq \le \fq' \ \text{and} \ \lambda \ge 1.1 \implies \lambda \fq \lesssim \lambda \fq'\,, 10\fq \lesssim \fq' \ \text{and} \ \scI(\fq) \ne \scI(\fq') \implies 100 \fq \lesssim 100 \fq'\,, 2\fq \lesssim \fq' \ \text{and} \ \scI(\fq) \ne \scI(\fq') \implies 4 \fq \lesssim 500 \fq'\,.  
**FL** `/-- Lemma 5.3.3, Equation (5.3.5) -/ lemma wiggle_order_500 (hp : smul 2 p ≤ smul 1 p') (hn : 𝓘 p ≠ 𝓘 p') : smul 4 p ≤ smul 500 p' := calc _ ≤ smul (2 + C2_1_2 a * 500) p := smul_mono_left (by linarith [C2_1_2_le_inv_256 (X := X)]) _ ≤ _ := smul_C2_1_2 500 zero_lt_one hn hp`

B (ergodic-theory, no_internal_dependencies): **NL** Each block inclusion is a co-isometry onto its factor: for every \(j\), \(E_j E_j^{*} = 1\) on \(\C^{n_A}\), and symmetrically \(F_i F_i^{*} = 1\) on \(\C^{n_B}\) .  
**FL** `/-- Each block-inclusion `Eⱼ` is a co-isometry: `Eⱼ Eⱼᴴ = 1` on the `A` factor. -/ theorem krausInclusionRight_mul_conjTranspose (j : nB) : krausInclusionRight j * (krausInclusionRight j)ᴴ = (1 : Matrix nA nA ℂ)`

Label: ________

## 17. likely_same

A (brownian-motion, no_internal_dependencies): **NL** Let $T$ be a time domain and let $\sigma, \tau$ be functions $\Omega \to T \cup \{\infty\}$. We define [\![\sigma, \tau]\!] &= \{(t, \omega) \in T \times \Omega \mid \sigma(\omega) \le t \le \tau(\omega)\} \:, \\ [\![\sigma, \tau[\![ &= \{(t, \omega) \in T \times \Omega \mid \sigma(\omega) \le t < \tau(\omega)\} \:, \\ ]\!]\sigma, \tau]\!] &= \{(t, \omega) \in T \times \Omega \mid \sigma(\omega) < t \le \tau(\omega)\} \:, \\ ]\!]\sigma, \tau[\![ &= \{(t, \omega) \in T \times \Omega \mid \sig ...  
**FL** `/-- The closed stochastic interval `[[σ, τ]] = {(t, ω) | σ ω ≤ t ≤ τ ω}`. -/ def stochIcc (σ τ : Ω → WithTop ι) : Set (ι × Ω)`

B (ergodic-theory, no_internal_dependencies): **NL** For each \(j\in n_B\), the \emph{right block-inclusion operator} \(E_j\in\Matrix_{n_A,\,n_A\times n_B}(\C)\) is the co-isometry onto the \(A\)-factor picking out the \(j\)-th \(B\)-slice, \[ (E_j)_{a,\,(a',j')} \;=\; [\,(a',j') = (a,j)\,]. \] The \emph{left block-inclusion operator} \(F_i\in\Matrix_{n_B,\,n_A\times n_B}(\C)\), \((F_i)_{b,\,(i',b')} = [\,(i',b') = (i,b)\,]\), is defined symmetrically for the \(A\)-factor.  
**FL** `/-- Explicit block-inclusion Kraus matrix `E j : nA → (nA × nB)`, `E j a p = [p = (a,j)]`. -/ def krausInclusionRight (j : nB) : Matrix nA (nA × nB) ℂ`

Label: ________

## 18. likely_same

A (brownian-motion, no_internal_dependencies): **NL** A countable intersection of $F$-analytic sets is $F$-analytic.  
**FL** `lemma IsPavingAnalytic.iInter {s : ℕ → Set 𝓧} (hs : ∀ n, IsPavingAnalytic p (s n)) : IsPavingAnalytic p (⋂ n, s n)`

B (ergodic-theory, no_internal_dependencies): **NL** Both partial traces are genuine sums of Kraus conjugations: \[ \Tr_B M \;=\; \sum_{j\in n_B} E_j\,M\,E_j^{*}, \qquad \Tr_A M \;=\; \sum_{i\in n_A} F_i\,M\,F_i^{*}. \] The left analogue is \texttt{partialTraceLeft\_eq\_kraus}.  
**FL** `/-- Literal explicit-Kraus form of the right partial trace. -/ theorem partialTraceRight_eq_kraus (M : Matrix (nA × nB) (nA × nB) ℂ) : partialTraceRight M = ∑ j : nB, krausInclusionRight j * M * (krausInclusionRight j)ᴴ`

Label: ________

## 19. likely_same

A (metriclearning, dependency_chain): **NL** Let $-S\le s_1\le s_2\le S$ and let $x_1,x_2\in X$. Define \varphi(y) := \overline{K_{s_1}(x_1, y)} K_{s_2}(x_2, y) \, . If $\varphi(y)\neq 0$, then y\in B(x_1, D^{s_1})\, . Moreover, we have with $\tau = 1/a$ \|\varphi\|_{C^\tau(B(x_1, 2 D^{s_1}))}\le \frac{2^{231 a^3}}{\mu(B(x_1, D^{s_1}))\mu(B(x_2, D^{s_2}))} \, .  
**FL** `/-- Def 6.2.1 (from Lemma 6.2.1), denoted by `φ(y)` in the blueprint. -/ def correlation (s₁ s₂ : ℤ) (x₁ x₂ y : X) : ℂ := conj (Ks s₁ x₁ y) * Ks s₂ x₂ y`

B (ergodic-theory, dependency_chain): **NL** The \emph{norm form} \(Q(p,q) = p^2 - p q - q^2\) of the cat-map matrix \(A = \bigl( 2&1\\1&1 \bigr)\) is the norm form of the ring \(\Z[\varphi]\) (discriminant \(5\)). It is exactly \(A\)-invariant, \(Q(A^k n) = Q(n)\) ( ), and --- being the norm of a nonzero element of \(\Z[\varphi]\) --- never vanishes on a nonzero lattice vector ( ), hence \(\abs{Q(n)}\ge 1\) there.  
**FL** `/-- The `A`-invariant integer norm form of the cat map: the norm of `ℤ[φ]` (discriminant `5`). -/ def Qform (n : Fin 2 → ℤ) : ℤ`

Label: ________

## 20. likely_same

A (metriclearning, no_internal_dependencies): **NL** We have for all $x\in G\setminus G'$ \sum_{\fp\in \fP}T_{\fp} f(x)= \sum_{s=\sigma_1(x)}^{\sigma_2(x)} \int K_{s}(x,y) f(y) e(\tQ(x)(y)-\tQ(x)(x))\, d\mu(y).  
**FL** `/-- Lemma 4.0.3 -/ theorem tile_sum_operator {G' : Set X} {f : X → ℂ} {x : X} (hx : x ∈ G \ G') : ∑ (p : 𝔓 X), carlesonOn p f x = ∑ s ∈ Icc (σ₁ x) (σ₂ x), ∫ y, Ks s x y * f y * exp (I * (Q x y - Q x x)) := by classical rw [𝔓_biUnion, Finset.sum_biUnion]; swap · exact fun s _ s' _ hss' A hAs hAs' p pA ↦ False.elim <| hss' (𝔰_eq (hAs pA) ▸ 𝔰_eq (hAs' pA)) rw [← (Icc (-S : ℤ) S).toFinset.sum_filter_add_sum_filter_not (fun s ↦ s ∈ Icc (σ₁ x) (σ₂ x))] rw [Finset.sum_eq_zero sum_eq_zero_of_notMem_ ...`

B (ergodic-theory, no_internal_dependencies): **NL** The left shift is \(2\)-Lipschitz for the \(\texttt{PiNat}\) ultrametric ( ), hence continuous; the full shift over a finite discrete alphabet is compact by Tychonoff.  
**FL** `/-- The left shift is `2`-Lipschitz for the `PiNat` ultrametric. If `x, y` first differ at index `k` then `shiftMap x, shiftMap y` first differ at index `≥ k - 1`, so their distance grows by at most the factor `2`. The constant `2` is *tight*: with `x = (0,1,0,0,…)`, `y = (0,0,0,0,…)` one has `dist x y = 1/2` but `dist (shiftMap x) (shiftMap y) = 1`. -/ theorem lipschitzWith_two_shiftMap : LipschitzWith 2 (shiftMap (α₀ := α₀))`

Label: ________

## 21. boundary_uncertain

A (brownian-motion, no_internal_dependencies): **NL** The elementary stochastic integrals $\bullet_B$, $\bullet_L$ and $\bullet_{\mathbb{R}}$ are linear in both arguments.  
**FL** `@[simp] lemma integral_zero_left (X : ι → Ω → F) : integral B (0 : SimpleProcess E 𝓕) X = fun _ ↦ 0`

B (metriclearning, no_internal_dependencies): **NL** Let $f$ be a measurable function with $|f| \le 1$. Then the function \[ G: X \times \Theta \times (0,\infty) \times (0, \infty) \to \mathbb{C} \] \[ G(x, \mfa, R_1, R_2) := \int_{R_1 < \rho(x,y) < R_2} K(x,y) f(y) e(\mfa(y)) \, \mathrm{d}\mu(y) \] is continuous in $\mfa$ for fixed $x, R_1, R_2$. It is right-continuous in $R_1$ for fixed $x, \vartheta, R_2$ and left-continuous in $R_2$ for fixed $x, \vartheta, R_1$. Finally, it is measurable in $x$ and bounded for fixed $\vartheta, R_1, R_2$.  
**FL** `lemma continuous_carlesonOperatorIntegrand (mf : Measurable f) (nf : (‖f ·‖) ≤ 1) (hR₁ : 0 < R₁) : Continuous (carlesonOperatorIntegrand K · R₁ R₂ f x) := by rcases le_or_gt R₂ R₁ with hR₂ | hR₂ · unfold carlesonOperatorIntegrand; rw [Annulus.oo_eq_empty (by simp [hR₂])] simp_rw [setIntegral_empty]; exact continuous_const lift R₁ to ℝ≥0 using hR₁.le lift R₂ to ℝ≥0 using (hR₁.trans hR₂).le rw [NNReal.coe_pos] at hR₁; rw [NNReal.coe_lt_coe] at hR₂ have R₂pos := hR₁.trans hR₂ rw [continuous_iff ...`

Label: ________

## 22. boundary_uncertain

A (metriclearning, no_internal_dependencies): **NL** We have that $$ \fL_0(k,n) = \dot{\bigcup_{0 \le l < n}} \fL_0(k,n,l)\,, $$ where each $\fL_0(k,n,l)$ is an antichain.  
**FL** `/-- Main part of Lemma 5.5.2. -/ lemma iUnion_L0' : ⋃ (l < n), 𝔏₀' (X := X) k n l = 𝔏₀ k n := by classical refine iUnion_lt_minLayer_iff_bounded_series.mpr fun p ↦ ?_ suffices ¬∃ s : LTSeries (𝔏₀ (X := X) k n), s.length = n by rcases lt_or_ge p.length n with c | c · exact c · exact absurd ⟨p.take ⟨n, by lia⟩, by rw [RelSeries.take_length]⟩ this by_contra h; obtain ⟨s, hs⟩ := h; let sl := s.last; have dsl := sl.2.1.2.1 simp_rw [dens', lt_iSup_iff, mem_singleton_iff, exists_prop, exists_eq_lef ...`

B (ergodic-theory, dependency_chain): **NL** For \(2 < s\) the family \(n\mapsto\langle n\rangle^{-s}\) is summable over \(\Z^2\), and the sum over any set of frequencies with \(\langle n\rangle\ge R\) is at most \(C_s\,R^{-(s-2)/2}\) ( ), with \(C_s\) the total sum of the faster-decaying family \(\langle n\rangle^{-(s+2)/2}\). This is exactly the shape the mixing argument consumes to bound a geometric tail \(\sum_{\langle b\rangle>\lambda_+^{k/2}} K\langle b\rangle^{-s} \le C\,\theta^{k}\).  
**FL** `/-- **The key lattice-sum estimate.** For `2 < s`, the Japanese-bracket family `n ↦ ⟨n⟩^(-s)` is summable over the frequency lattice `ℤ²`. We dominate `⟨n⟩^(-s)` by a product of one-dimensional factors at exponent `-s/2 < -1` and transport the resulting product summability from `ℤ × ℤ` along `finTwoArrowEquiv`. -/ theorem summable_bracket_rpow {s : ℝ} (hs : 2 < s) : Summable (fun n : Fin 2 → ℤ => bracket n ^ (-s))`

Label: ________

## 23. boundary_uncertain

A (metriclearning, no_internal_dependencies): **NL** We have that $$ \fL_0(k,n) = \dot{\bigcup_{0 \le l < n}} \fL_0(k,n,l)\,, $$ where each $\fL_0(k,n,l)$ is an antichain.  
**FL** `/-- Main part of Lemma 5.5.2. -/ lemma iUnion_L0' : ⋃ (l < n), 𝔏₀' (X := X) k n l = 𝔏₀ k n := by classical refine iUnion_lt_minLayer_iff_bounded_series.mpr fun p ↦ ?_ suffices ¬∃ s : LTSeries (𝔏₀ (X := X) k n), s.length = n by rcases lt_or_ge p.length n with c | c · exact c · exact absurd ⟨p.take ⟨n, by lia⟩, by rw [RelSeries.take_length]⟩ this by_contra h; obtain ⟨s, hs⟩ := h; let sl := s.last; have dsl := sl.2.1.2.1 simp_rw [dens', lt_iSup_iff, mem_singleton_iff, exists_prop, exists_eq_lef ...`

B (ergodic-theory, dependency_chain): **NL** Instantiating the suspension functor twice at time \(1\) yields two suspension-flow factor maps: the first ( ) is \emph{injective} --- the conjugacy stage, cat suspension \(\cong\) SFT\(_5\) suspension --- and the second ( ) is a genuine non-injective flow factor onto the two-symbol suspension with a \emph{strict} flow-entropy drop \(h(\zeta^{(2)}_1)\le\log 2 < \log\!\big((3+\sqrt5)/2\big) = h(\zeta^{\mathrm{cat}}_1)\). All three levels are alive, with the merged level bracketed in \([\log\l ...  
**FL** `/-- **Stage-2 suspension-flow factor map** (golden `SFT₅` suspension → two-symbol suspension), the descent of the `1`-block source merge to the flows. -/ noncomputable def flowFactor2 : SuspensionSpace biShiftEquiv (measurable_oneRoof (α₀ := Fin 5)) → SuspensionSpace biShiftEquiv (measurable_oneRoof (α₀ := Fin 2))`

Label: ________

## 24. boundary_uncertain

A (metriclearning, no_internal_dependencies): **NL** Let $f$ be a measurable function with $|f| \le 1$. Then the function \[ G: X \times \Theta \times (0,\infty) \times (0, \infty) \to \mathbb{C} \] \[ G(x, \mfa, R_1, R_2) := \int_{R_1 < \rho(x,y) < R_2} K(x,y) f(y) e(\mfa(y)) \, \mathrm{d}\mu(y) \] is continuous in $\mfa$ for fixed $x, R_1, R_2$. It is right-continuous in $R_1$ for fixed $x, \vartheta, R_2$ and left-continuous in $R_2$ for fixed $x, \vartheta, R_1$. Finally, it is measurable in $x$ and bounded for fixed $\vartheta, R_1, R_2$.  
**FL** `lemma continuous_carlesonOperatorIntegrand (mf : Measurable f) (nf : (‖f ·‖) ≤ 1) (hR₁ : 0 < R₁) : Continuous (carlesonOperatorIntegrand K · R₁ R₂ f x) := by rcases le_or_gt R₂ R₁ with hR₂ | hR₂ · unfold carlesonOperatorIntegrand; rw [Annulus.oo_eq_empty (by simp [hR₂])] simp_rw [setIntegral_empty]; exact continuous_const lift R₁ to ℝ≥0 using hR₁.le lift R₂ to ℝ≥0 using (hR₁.trans hR₂).le rw [NNReal.coe_pos] at hR₁; rw [NNReal.coe_lt_coe] at hR₂ have R₂pos := hR₁.trans hR₂ rw [continuous_iff ...`

B (ergodic-theory, no_internal_dependencies): **NL** For the suspension flow of \(\operatorname{catTorus}\) under the unit roof \(\tau\equiv 1\), a flow observable \(F\) that is \(\operatorname{embDist}\)-Hölder (\(0 < r\le 1\)) and bounded, with interval-integrable fibre restrictions, is a \emph{Hölder} flow coboundary iff every periodic Birkhoff sum of its induced base observable vanishes --- equivalently ( ) iff every closed-orbit integral of \(F\) vanishes.  
**FL** `/-- **Flow-native form** of `livsic_catSuspensionHolderFlow`: the obstruction is phrased as the vanishing of every closed-orbit integral of `F` (period `birkhoffSum catTorus catRoof n p = n` for the unit roof). Obtained from the abstract `livsic_holderFlow_constRoof_orbitIntegral`. -/ theorem livsic_catSuspensionHolderFlow_orbitIntegral {CF rr : ℝ≥0} (hrr0 : 0 < rr) (hrr1 : rr ≤ 1) (F : SuspensionSpace catTorusEquiv measurable_catRoof → ℝ) (hF : ∀ p q, |F p - F q| ≤ (CF : ℝ) * embDist catTor ...`

Label: ________

## 25. boundary_uncertain

A (metriclearning, dependency_chain): **NL** Let $\mfa\in\Mf$ and {$N$} be an integer. Let $\fp_{\mfa}$ be a tile with $\mfa\in B_{\fp_{\mfa}}(\fcc(\fp_{\mfa}), 2^{N+1})$. Then we have \sum_{\fp\in\mathfrak{A}_{\mfa,N}: \ps(\fp_{\mfa})<\ps(\fp)}\mu(E(\fp)\cap G \cap \scI(\fp_{\mfa})) \le \mu (E_2(2^{N+3},\fp_{\mfa})) \, .  
**FL** `open Classical in /-- Lemma 6.3.3. -/ lemma local_antichain_density {𝔄 : Set (𝔓 X)} (h𝔄 : IsAntichain (· ≤ ·) 𝔄) (ϑ : Θ X) (N : ℕ) {p' : 𝔓 X} (hp' : ϑ ∈ ball_(p') (𝒬 p') (2 ^ (N + 1))) : ∑ p ∈ 𝔄_aux 𝔄 ϑ N with 𝔰 p' < 𝔰 p, volume (E p ∩ G ∩ 𝓘 p') ≤ volume (E₂ (2 ^ (N + 3)) p') := by rw [← MeasureTheory.measure_biUnion_finset _ (fun _ _ ↦ MeasurableSet.inter (measurableSet_E.inter measurableSet_G) coeGrid_measurable)] · apply measure_mono simp only [Finset.mem_filter, iUnion_subset_iff, and_im ...`

B (ergodic-theory, no_internal_dependencies): **NL** For a measurable a.e.\ transfer function of an \(r\)-Hölder \(\varphi\) over the two-sided Bernoulli measure, and for a.e.\ \emph{stable} pair (two pasts, one shared future) the values of \(u\) differ by at most \(C\theta/(1-\theta)\); symmetrically for a.e.\ \emph{unstable} pair (two futures, one shared past), .  
**FL** `/-- **Unstable (same-past) essential oscillation of the transfer function.** If `φ` is `r`-Hölder and `u` is a measurable a.e. transfer function for the forward cocycle `φ` over `bernZ ν`, then for a.e. unstable pair (two futures, one shared past) the values of `u` differ by at most `C·θ/(1−θ)`. Reversing the cocycle to `ψ = −φ∘σ̃⁻¹` makes `u` a transfer function for `(σ̃⁻¹, ψ)`; Lusin plus reverse Fatou plus the deterministic common-returns lemma then finish, using no ergodic theorem and no ...`

Label: ________

## 26. boundary_uncertain

A (metriclearning, no_internal_dependencies): **NL** Let $z\in X$ and $R>0$. Let $\varphi: X \to \mathbb{C}$ be a function supported in the ball $B:=B(z,R)$ with finite norm $\|\varphi\|_{C^\tau(B(z, 2R))}$. Let $0<t \leq 1$. There exists a function $\tilde \varphi : X \to \mathbb{C}$, supported in $B(z,2R)$, such that for every $x\in X$ |\varphi(x) - \tilde \varphi(x)| \leq (t/2)^{\tau} \|\varphi\|_{C^\tau(B(z,2R))} and \|\tilde \varphi\|_{\Lip(B(z,2R))} \leq 2^{4a}t^{-1-a} \|\varphi\|_{C^{\tau}(B(z,2R))}\, .  
**FL** `/-- Part of Lemma 8.0.1. -/ lemma support_holderApprox_subset {z : X} {R t : ℝ} (hR : 0 < R) {φ : X → ℂ} (hφ : φ.support ⊆ ball z R) (ht : t ∈ Ioc (0 : ℝ) 1) : support (holderApprox R t φ) ⊆ ball z (2 * R) := by convert support_holderApprox_subset_aux hR hφ ht using 2 ring`

B (ergodic-theory, no_internal_dependencies): **NL** For a measurable a.e.\ transfer function of an \(r\)-Hölder \(\varphi\) over the two-sided Bernoulli measure, and for a.e.\ \emph{stable} pair (two pasts, one shared future) the values of \(u\) differ by at most \(C\theta/(1-\theta)\); symmetrically for a.e.\ \emph{unstable} pair (two futures, one shared past), .  
**FL** `/-- **Unstable (same-past) essential oscillation of the transfer function.** If `φ` is `r`-Hölder and `u` is a measurable a.e. transfer function for the forward cocycle `φ` over `bernZ ν`, then for a.e. unstable pair (two futures, one shared past) the values of `u` differ by at most `C·θ/(1−θ)`. Reversing the cocycle to `ψ = −φ∘σ̃⁻¹` makes `u` a transfer function for `(σ̃⁻¹, ψ)`; Lusin plus reverse Fatou plus the deterministic common-returns lemma then finish, using no ergodic theorem and no ...`

Label: ________

## 27. boundary_uncertain

A (brownian-motion, no_internal_dependencies): **NL** The elementary stochastic integrals $\bullet_B$, $\bullet_L$ and $\bullet_{\mathbb{R}}$ are linear in both arguments.  
**FL** `@[simp] lemma integral_smul_left (c : ℝ) (V : SimpleProcess E 𝓕) (X : ι → Ω → F) : integral B (c • V) X = c • integral B V X`

B (ergodic-theory, no_internal_dependencies): **NL** \item \textbf{One-sided MET (filtration form),} : there are finitely many distinct Lyapunov exponents \(\lambda_1 > \cdots > \lambda_k\) and, for \(\mu\)-a.e.\ \(x\), a strictly decreasing, \(A\)-equivariant, measurable filtration \[ \mathrm{EuclideanSpace}\ \R\ (\mathrm{Fin}\ d) = V^0_x \supsetneq V^1_x \supsetneq \cdots \supsetneq V^k_x = \{0\} \] along which \(\tfrac1n \log\norm{A^{(n)}(x)\,v} \to \lambda_i\) for every \(v \in V^i_x \setminus V^{i+1}_x\). This is the central result; it is ...  
**FL** `/-- **Oseledets multiplicative ergodic theorem (one-sided, filtration form).** Let `μ` be a probability measure, `T : X → X` ergodic measure-preserving, and `A : X → Matrix (Fin d) (Fin d) ℝ` a measurable cocycle generator with `det (A x) ≠ 0` and `log⁺‖A‖, log⁺‖A⁻¹‖ ∈ L¹(μ)`. Then there are `k` distinct Lyapunov exponents `lam : Fin k → ℝ` (strictly decreasing) and a measurable family of subspaces `V : Fin (k+1) → X → Submodule ℝ (EuclideanSpace ℝ (Fin d))` forming, `μ`-a.e., a strictly dec ...`

Label: ________

## 28. boundary_uncertain

A (brownian-motion, no_internal_dependencies): **NL** For $M$ a square integrable martingale, we have $M_t \to M_\infty$ almost surely and in $L^2$ as $t \to \infty$~.  
**FL** `lemma IsSquareIntegrable.tendsto_eLpNorm_two_limitProcess (hX : IsSquareIntegrable X 𝓕 P) : Tendsto (fun i ↦ eLpNorm (X i - 𝓕.limitProcess X P) 2 P) atTop (𝓝 0)`

B (ergodic-theory, dependency_chain): **NL** Let \(g_k\) be the conditional information function of \(P\) given the \(k\)-th Breiman conditioning \(\sigma\)-algebra \(\mathcal C_k = \sigma(T^{-1}\bigvee_{j=0}^{k-1}T^{-j}P)\), and let \(g^{*} = \sup_k g_k\) be the Chung maximal information function ( , valued in \([0,\infty]\)). Then for every cell \(P_{i_0}\) and every \(\lambda > 0\), \[ \mu\bigl(\{x \in P_{i_0} \mid g^{*}(x) > \lambda\}\bigr) \;\le\; e^{-\lambda}. \] Consequently \(g^{*} \in L^1(\mu)\), with \(\int g^{*}\,d\mu \le H( ...  
**FL** `/-- **`g* ∈ L¹`.** Combining the layer-cake bridge with the proved tail-integral bound `lintegral_tail_sum_le` (≤ `H(P) + 1`), the Chung maximal information function is integrable. -/ theorem lintegral_condInfoMaxFun_lt_top : ∫⁻ x, condInfoMaxFun hT P x ∂μ < ∞`

Label: ________

## 29. boundary_uncertain

A (brownian-motion, no_internal_dependencies): **NL** For $M$ a square integrable martingale, we have $M_t \to M_\infty$ almost surely and in $L^2$ as $t \to \infty$~.  
**FL** `lemma IsSquareIntegrable.tendsto_eLpNorm_two_limitProcess (hX : IsSquareIntegrable X 𝓕 P) : Tendsto (fun i ↦ eLpNorm (X i - 𝓕.limitProcess X P) 2 P) atTop (𝓝 0)`

B (metriclearning, disconnected_with_dependencies): **NL** There exists a family of functions $\chi_J$, $J \in \mathcal{J}'$ such that \mathbf{1}_{\scI(\fu_1)} = \sum_{J \in \mathcal{J}'} \chi_J\,, and for all $J \in \mathcal{J}'$ and all $y,y' \in \scI(\fu_1)$ 0 \leq \chi_J(y) \leq \mathbf{1}_{B(J)}(y)\,, |\chi_J(y) - \chi_J(y')| \le 2^{227a^3} \frac{\rho(y,y')}{D^{s(J)}}\,.  
**FL** `open scoped Classical in /-- Part of Lemma 7.5.2. -/ lemma sum_χ (hu₁ : u₁ ∈ t) (hu₂ : u₂ ∈ t) (hu : u₁ ≠ u₂) (h2u : 𝓘 u₁ ≤ 𝓘 u₂) (x : X) : ∑ J ∈ 𝓙₅ t u₁ u₂, χ t u₁ u₂ J x = (𝓘 u₁ : Set X).indicator 1 x := by simp_rw [χ, ← Finset.sum_div, NNReal.div_self_eq_ite, indicator, Pi.one_apply] refine if_congr ?_ rfl rfl simp_rw [Finset.sum_pos_iff, mem_toFinset, χtilde_pos_iff] conv_lhs => enter [1, J]; rw [and_rotate] rw [exists_and_left, Grid.mem_def, and_iff_left_iff_imp, ← union_𝓙₅ hu₁ hu₂ hu h ...`

Label: ________

## 30. boundary_uncertain

A (brownian-motion, no_internal_dependencies): **NL** Let $T$ be a time domain and let $\sigma, \tau$ be functions $\Omega \to T \cup \{\infty\}$. We define [\![\sigma, \tau]\!] &= \{(t, \omega) \in T \times \Omega \mid \sigma(\omega) \le t \le \tau(\omega)\} \:, \\ [\![\sigma, \tau[\![ &= \{(t, \omega) \in T \times \Omega \mid \sigma(\omega) \le t < \tau(\omega)\} \:, \\ ]\!]\sigma, \tau]\!] &= \{(t, \omega) \in T \times \Omega \mid \sigma(\omega) < t \le \tau(\omega)\} \:, \\ ]\!]\sigma, \tau[\![ &= \{(t, \omega) \in T \times \Omega \mid \sig ...  
**FL** `/-- The left-open stochastic interval `]]σ, τ]] = {(t, ω) | σ ω < t ≤ τ ω}`. -/ def stochIoc (σ τ : Ω → WithTop ι) : Set (ι × Ω)`

B (ergodic-theory, connected_dense_or_cyclic): **NL** Let \(T\) be measure preserving and assume the in-measure SMB upper bound of \Cref{upperSMBInMeasure_of_ergodic}. Write \(h = h(P,T)\). For every \(\varepsilon > 0\) and all sufficiently large \(N\), there is a finite set \(S\) of rank-\(N\) names \(g : \Fin N \to \iota\) with \[ \mu\Bigl(\bigcup_{g\in S}\;\bigcap_{k<N} T^{-k}P_{g(k)}\Bigr) \;\ge\; 1 - \varepsilon \qquad\text{and}\qquad \#S \;\le\; \bigl\lfloor e^{N(h+\varepsilon)} \bigr\rfloor. \] The set \(S\) is the set of \emph{good name ...  
**FL** `/-- **Pigeonhole count of the good names.** Since the join cells are pairwise `μ`-a.e. disjoint, the sum of the measures of the good cells equals the measure of their union, which is at most `1`; as each good cell has measure `≥ exp(−N·R)`, the number of good names is at most `exp(N·R)`. This is the elementary half of the AEP covering bound: it holds **unconditionally** (no SMB, no ergodicity), for *any* rate `R`. The covering half (that the good names *cover* most of the space) is the SMB u ...`

Label: ________

## 31. boundary_uncertain

A (metriclearning, disconnected_with_dependencies): **NL** There exists a family of functions $\chi_J$, $J \in \mathcal{J}'$ such that \mathbf{1}_{\scI(\fu_1)} = \sum_{J \in \mathcal{J}'} \chi_J\,, and for all $J \in \mathcal{J}'$ and all $y,y' \in \scI(\fu_1)$ 0 \leq \chi_J(y) \leq \mathbf{1}_{B(J)}(y)\,, |\chi_J(y) - \chi_J(y')| \le 2^{227a^3} \frac{\rho(y,y')}{D^{s(J)}}\,.  
**FL** `open scoped Classical in /-- Part of Lemma 7.5.2. -/ lemma sum_χ (hu₁ : u₁ ∈ t) (hu₂ : u₂ ∈ t) (hu : u₁ ≠ u₂) (h2u : 𝓘 u₁ ≤ 𝓘 u₂) (x : X) : ∑ J ∈ 𝓙₅ t u₁ u₂, χ t u₁ u₂ J x = (𝓘 u₁ : Set X).indicator 1 x := by simp_rw [χ, ← Finset.sum_div, NNReal.div_self_eq_ite, indicator, Pi.one_apply] refine if_congr ?_ rfl rfl simp_rw [Finset.sum_pos_iff, mem_toFinset, χtilde_pos_iff] conv_lhs => enter [1, J]; rw [and_rotate] rw [exists_and_left, Grid.mem_def, and_iff_left_iff_imp, ← union_𝓙₅ hu₁ hu₂ hu h ...`

B (ergodic-theory, dependency_chain): **NL** The \(1\)-block source merge \(\operatorname{mergeSrc} : (\operatorname{Fin} 5)^{\Z}\to(\operatorname{Fin} 2)^{\Z}\), \(y\mapsto(k\mapsto\operatorname{src}(y\,k))\), composed with the coding is the coarse itinerary \(\operatorname{coarseSymb}\); its image two-symbol system has entropy \(= h(\operatorname{catTorus}, \operatorname{coarseAWPartition})\le\log 2 < \log\lambda_+\) ( for the exact value): a genuine lumping with a strict entropy drop.  
**FL** `/-- **The merged (two-symbol) system entropy equals `h(catTorus, coarseAWPartition)`.** The coordinate partition two-sidedly generates the merged shift, so the generator theorem collapses `h(merged)` to the partition entropy of the coordinate partition; the factor-relative invariance carries it back through `coarseSymb` to the coarse Adler–Weiss partition on the cat map. -/ theorem ksEntropy_mapCoarseSymb_eq : Entropy.ksEntropy measurePreserving_biShiftEquiv_mapCoarseSymb = ((Entropy.ksEntro ...`

Label: ________

## 32. boundary_uncertain

A (metriclearning, dependency_chain): **NL** Let $(\mathcal{D}, c, s)$ be a grid structure. Denote for cubes $I \in \mathcal{D}$ $$ I^\circ := B(c(I), \frac{1}{4} D^{s(I)})\,. $$ Let $I, J \in \mathcal{D}$ with $I \subset J$. Then for all $\mfa, \mfb \in\Mf$ we have $$ d_{I^\circ}(\mfa, \mfb) \le d_{J^\circ}(\mfa, \mfb)\,, $$ and if $I \ne J$ then we have $$ d_{I^\circ}(\mfa, \mfb) \le 2^{-95a} d_{J^\circ}(\mfa, \mfb)\,. $$  
**FL** `/-- Stronger version of Lemma 2.1.2. -/ lemma dist_strictMono {I J : Grid X} (hpq : I < J) {f g : Θ X} : dist_{I} f g ≤ C2_1_2 a * dist_{J} f g := by calc _ ≤ dist_{c I, 4 * D ^ s I} f g := cdist_mono (ball_subset_ball (by simp_rw [div_eq_inv_mul, defaultD]; gcongr; norm_num)) _ ≤ 2 ^ (-𝕔 * (a : ℝ)) * dist_{c I, 4 * D ^ (s I + 1)} f g := by rw [← div_le_iff₀' (by positivity), neg_mul, Real.rpow_neg zero_le_two, div_inv_eq_mul, mul_comm] convert le_cdist_iterate (x := c I) (r := 4 * D ^ s I)  ...`

B (ergodic-theory, connected_dense_or_cyclic): **NL** Let \(T\) be measure preserving and assume the in-measure SMB upper bound of \Cref{upperSMBInMeasure_of_ergodic}. Write \(h = h(P,T)\). For every \(\varepsilon > 0\) and all sufficiently large \(N\), there is a finite set \(S\) of rank-\(N\) names \(g : \Fin N \to \iota\) with \[ \mu\Bigl(\bigcup_{g\in S}\;\bigcap_{k<N} T^{-k}P_{g(k)}\Bigr) \;\ge\; 1 - \varepsilon \qquad\text{and}\qquad \#S \;\le\; \bigl\lfloor e^{N(h+\varepsilon)} \bigr\rfloor. \] The set \(S\) is the set of \emph{good name ...  
**FL** `/-- **Pigeonhole count of the good names.** Since the join cells are pairwise `μ`-a.e. disjoint, the sum of the measures of the good cells equals the measure of their union, which is at most `1`; as each good cell has measure `≥ exp(−N·R)`, the number of good names is at most `exp(N·R)`. This is the elementary half of the AEP covering bound: it holds **unconditionally** (no SMB, no ergodicity), for *any* rate `R`. The covering half (that the good names *cover* most of the space) is the SMB u ...`

Label: ________

## 33. boundary_uncertain

A (metriclearning, dependency_chain): **NL** Let $(\mathcal{D}, c, s)$ be a grid structure. Denote for cubes $I \in \mathcal{D}$ $$ I^\circ := B(c(I), \frac{1}{4} D^{s(I)})\,. $$ Let $I, J \in \mathcal{D}$ with $I \subset J$. Then for all $\mfa, \mfb \in\Mf$ we have $$ d_{I^\circ}(\mfa, \mfb) \le d_{J^\circ}(\mfa, \mfb)\,, $$ and if $I \ne J$ then we have $$ d_{I^\circ}(\mfa, \mfb) \le 2^{-95a} d_{J^\circ}(\mfa, \mfb)\,. $$  
**FL** `/-- Stronger version of Lemma 2.1.2. -/ lemma dist_strictMono {I J : Grid X} (hpq : I < J) {f g : Θ X} : dist_{I} f g ≤ C2_1_2 a * dist_{J} f g := by calc _ ≤ dist_{c I, 4 * D ^ s I} f g := cdist_mono (ball_subset_ball (by simp_rw [div_eq_inv_mul, defaultD]; gcongr; norm_num)) _ ≤ 2 ^ (-𝕔 * (a : ℝ)) * dist_{c I, 4 * D ^ (s I + 1)} f g := by rw [← div_le_iff₀' (by positivity), neg_mul, Real.rpow_neg zero_le_two, div_inv_eq_mul, mul_comm] convert le_cdist_iterate (x := c I) (r := 4 * D ^ s I)  ...`

B (ergodic-theory, dependency_chain): **NL** Let \(g_k\) be the conditional information function of \(P\) given the \(k\)-th Breiman conditioning \(\sigma\)-algebra \(\mathcal C_k = \sigma(T^{-1}\bigvee_{j=0}^{k-1}T^{-j}P)\), and let \(g^{*} = \sup_k g_k\) be the Chung maximal information function ( , valued in \([0,\infty]\)). Then for every cell \(P_{i_0}\) and every \(\lambda > 0\), \[ \mu\bigl(\{x \in P_{i_0} \mid g^{*}(x) > \lambda\}\bigr) \;\le\; e^{-\lambda}. \] Consequently \(g^{*} \in L^1(\mu)\), with \(\int g^{*}\,d\mu \le H( ...  
**FL** `/-- **`g* ∈ L¹`.** Combining the layer-cake bridge with the proved tail-integral bound `lintegral_tail_sum_le` (≤ `H(P) + 1`), the Chung maximal information function is integrable. -/ theorem lintegral_condInfoMaxFun_lt_top : ∫⁻ x, condInfoMaxFun hT P x ∂μ < ∞`

Label: ________

## 34. boundary_uncertain

A (metriclearning, dependency_chain): **NL** Let $-S\le s_1\le s_2\le S$ and let $x_1,x_2\in X$. Define \varphi(y) := \overline{K_{s_1}(x_1, y)} K_{s_2}(x_2, y) \, . If $\varphi(y)\neq 0$, then y\in B(x_1, D^{s_1})\, . Moreover, we have with $\tau = 1/a$ \|\varphi\|_{C^\tau(B(x_1, 2 D^{s_1}))}\le \frac{2^{231 a^3}}{\mu(B(x_1, D^{s_1}))\mu(B(x_2, D^{s_2}))} \, .  
**FL** `/-- First part of Lemma 6.2.1 (eq. 6.2.2). -/ lemma mem_ball_of_correlation_ne_zero {s₁ s₂ : ℤ} {x₁ x₂ y : X} (hy : correlation s₁ s₂ x₁ x₂ y ≠ 0) : y ∈ ball x₁ (D ^ s₁) := by have hKs : Ks s₁ x₁ y ≠ 0 := by simp only [correlation, ne_eq, mul_eq_zero, map_eq_zero, not_or] at hy exact hy.1 rw [mem_ball, dist_comm] exact (dist_mem_Icc_of_Ks_ne_zero hKs).2.trans_lt (half_lt_self_iff.mpr (defaultD_pow_pos a s₁))`

B (ergodic-theory, no_internal_dependencies): **NL** \item \textbf{One-sided MET (filtration form),} : there are finitely many distinct Lyapunov exponents \(\lambda_1 > \cdots > \lambda_k\) and, for \(\mu\)-a.e.\ \(x\), a strictly decreasing, \(A\)-equivariant, measurable filtration \[ \mathrm{EuclideanSpace}\ \R\ (\mathrm{Fin}\ d) = V^0_x \supsetneq V^1_x \supsetneq \cdots \supsetneq V^k_x = \{0\} \] along which \(\tfrac1n \log\norm{A^{(n)}(x)\,v} \to \lambda_i\) for every \(v \in V^i_x \setminus V^{i+1}_x\). This is the central result; it is ...  
**FL** `/-- **Oseledets multiplicative ergodic theorem (one-sided, filtration form).** Let `μ` be a probability measure, `T : X → X` ergodic measure-preserving, and `A : X → Matrix (Fin d) (Fin d) ℝ` a measurable cocycle generator with `det (A x) ≠ 0` and `log⁺‖A‖, log⁺‖A⁻¹‖ ∈ L¹(μ)`. Then there are `k` distinct Lyapunov exponents `lam : Fin k → ℝ` (strictly decreasing) and a measurable family of subspaces `V : Fin (k+1) → X → Submodule ℝ (EuclideanSpace ℝ (Fin d))` forming, `μ`-a.e., a strictly dec ...`

Label: ________

## 35. boundary_uncertain

A (brownian-motion, dependency_chain): **NL** We say that a set $s$ of a measurable space $\mathcal{X}$ is measurably analytic for a measurable space $\mathcal{K}$ if it is the projection of a measurable set of $\mathcal{X} \times \mathcal{K}$. We say that $s$ is measurably analytic if it is measurably analytic for $\mathbb{R}$.  
**FL** `/-- A set `s` of a measurable space `𝓧` is measurably analytic for a measurable space `𝓚` if it is the projection of a measurable set of `𝓧 × 𝓚`. -/ def IsMeasurableAnalyticFor (𝓚 : Type*) [MeasurableSpace 𝓚] [MeasurableSpace 𝓧] (s : Set 𝓧) : Prop`

B (metriclearning, dependency_chain): **NL** If $\fu \sim \fu'$, then $\scI(u) = \scI(u')$ and B_{\fu}(\fcc(\fu), 100) \cap B_{\fu'}(\fcc(\fu'), 100) \neq \emptyset\ .  
**FL** `set_option backward.isDefEq.respectTransparency false in /-- Lemma 5.4.1, part 2. -/ lemma URel.not_disjoint (hu : u ∈ 𝔘₂ k n j) (hu' : u' ∈ 𝔘₂ k n j) (huu' : URel k n j u u') : ¬Disjoint (ball_(u) (𝒬 u) 100) (ball_(u') (𝒬 u') 100) := by classical by_cases e : u = u' · rw [e] exact not_disjoint_iff.mpr ⟨𝒬 u', mem_ball_self (by positivity), mem_ball_self (by positivity)⟩ simp_rw [URel, e, false_or] at huu'; obtain ⟨p, ⟨mp, np, sl₁⟩, sl₂⟩ := huu' by_cases e' : 𝓘 p = 𝓘 u' · refine not_disjoint_ ...`

Label: ________

## 36. boundary_uncertain

A (metriclearning, disconnected_with_dependencies): **NL** Let $f$ be a bounded, a.e. measurable function supported on a set of finite measure and let $\alpha>\frac{1}{\mu(X)}\int |f|\,d\mu$. Then there exists a bounded a.e. measurable function $g$ supported on a set of finite measure, a countable family of balls $B_{3,j}$ (where we allow $B_{3,1} = X$ in the special case that $\mu(X)<\infty$) % Do we actually need this parenthetical? such that each $x\in X$ is contained in at most $2^{6a}$ of the $B_{3,j}$, and a countable family of a.e. measurable ...  
**FL** `/-- Part of Lemma 10.2.5, equation (10.2.22) (finite case). -/ lemma volume_univ_le (hf : BoundedFiniteSupport f) (hX : ¬GeneralCase f α) (hα : 0 < α) : volume (univ : Set X) ≤ 2 ^ (2 * a) / α * eLpNorm f 1 volume := by convert maximal_theorem'' hα hf using 1 · simp_all [GeneralCase] · rw [ENNReal.mul_div_right_comm, C10_2_1_def]; rfl`

B (ergodic-theory, dependency_chain): **NL** Writing \(\langle n\rangle = \max\{1, \abs{n_0}, \abs{n_1}\}\) for the Japanese bracket of a frequency \(n\in\Z^2\) ( ), a function \(f:\mathbb{T}^2\to\C\) lies in \(\mathcal C_s = \operatorname{FourierDecay} s\) when its multivariate Fourier coefficients decay at least like \(\langle n\rangle^{-s}\): \(\ \norm{\hat f(n)} \le K\,\langle n\rangle^{-s}\) for some constant \(K\). Every character \(\texttt{mFourier}\,m\) lies in every class ( , its coefficients a Kronecker delta), and the class  ...  
**FL** `/-- **Trigonometric polynomials lie in every class.** A finite `ℂ`-linear combination of characters is in `FourierDecay sExp` for every `sExp`. Proved by induction on the index set, using closure under scalar multiples and integrable sums. -/ theorem fourierDecay_finsetSum {ι : Type*} (sExp : ℝ) (s : Finset ι) (c : ι → ℂ) (m : ι → Fin 2 → ℤ) : FourierDecay sExp (fun x => ∑ i ∈ s, c i • mFourier (m i) x)`

Label: ________

## 37. boundary_uncertain

A (brownian-motion, no_internal_dependencies): **NL** The elementary stochastic integrals $\bullet_B$, $\bullet_L$ and $\bullet_{\mathbb{R}}$ are linear in both arguments.  
**FL** `@[simp] lemma integral_smul_right (c : ℝ) (V : SimpleProcess E 𝓕) (X : ι → Ω → F) : integral B V (c • X) = c • integral B V X`

B (ergodic-theory, no_internal_dependencies): **NL** Let \((\alpha,\mu)\) be standard Borel with automorphism \(e\), and let \(Q : \N \to \mathrm{Set}\,\alpha\) be a countable family of measurable cells such that (i) the two-sided \(Q\)-itinerary recovers each set of a fixed standard-Borel generating sequence up to a \(\mu\)-null set, and (ii) the entropy terms \(i \mapsto \operatorname{negMulLog}\,\mu(Q_i)\) are summable. Then there is a countable family that two-sidedly generates \((\alpha,e,\mu)\) mod \(0\) and has finite static Shannon ent ...  
**FL** `/-- **The finite-entropy countable two-sided generator, from the recovery + entropy data directly.** A variant of `exists_countable_twoSided_generator_of_keaneSerafinData` that takes the two faithful conclusions of sub-problem A as hypotheses on a single countable family `Q : ℕ → Set α`: * `hrec`: the two-sided `Q`-itinerary recovers each standard-Borel generating set mod 0; and * `hent`: the static Shannon entropy is finite (`Summable (fun i => negMulLog (μ Qᵢ).toReal)`). The `recovers` hyp ...`

Label: ________

## 38. boundary_uncertain

A (metriclearning, disconnected_with_dependencies): **NL** Let $f$ be a bounded, a.e. measurable function supported on a set of finite measure and let $\alpha>\frac{1}{\mu(X)}\int |f|\,d\mu$. Then there exists a bounded a.e. measurable function $g$ supported on a set of finite measure, a countable family of balls $B_{3,j}$ (where we allow $B_{3,1} = X$ in the special case that $\mu(X)<\infty$) % Do we actually need this parenthetical? such that each $x\in X$ is contained in at most $2^{6a}$ of the $B_{3,j}$, and a countable family of a.e. measurable ...  
**FL** `/-- Part of Lemma 10.2.5, equation (10.2.22) (finite case). -/ lemma volume_univ_le (hf : BoundedFiniteSupport f) (hX : ¬GeneralCase f α) (hα : 0 < α) : volume (univ : Set X) ≤ 2 ^ (2 * a) / α * eLpNorm f 1 volume := by convert maximal_theorem'' hα hf using 1 · simp_all [GeneralCase] · rw [ENNReal.mul_div_right_comm, C10_2_1_def]; rfl`

B (ergodic-theory, dependency_chain): **NL** For a sub-\(\sigma\)-algebra \(\mathcal A\) of a standard Borel space, the \emph{conditional information function} of \(P\) given \(\mathcal A\) is \[ g_{\mathcal A}(x) \;=\; \sum_i \mathbf 1_{P_i}(x)\cdot \bigl(-\log \mu[P_i \mid \mathcal A](x)\bigr), \] the conditional probability realized by the regular conditional probability kernel; exactly one indicator survives at each point. Its integral is the conditional entropy: for \(\mathcal A \le m_\alpha\), \(\int g_{\mathcal A}\,d\mu = H(P \m ...  
**FL** `/-- The **conditional information function** of the finite partition `P` given the sub-σ-algebra `𝒜`: `g𝒜(x) = ∑ᵢ 𝟙_{Pᵢ}(x)·(-log μ⟦Pᵢ | 𝒜⟧(x))`, the surprise of learning a point's `P`-cell once the information in `𝒜` is known. Here `μ⟦Pᵢ | 𝒜⟧(x)` is realized by the regular conditional probability `(condExpKernel μ 𝒜 x) (Pᵢ)`. Exactly one indicator survives at each `x` (the one for its own cell), so `g𝒜` is the pointwise limit, as `𝒜 ↑ 𝒞∞`, of the per-step information functions in the Breima ...`

Label: ________

## 39. boundary_uncertain

A (brownian-motion, no_internal_dependencies): **NL** The elementary stochastic integrals $\bullet_B$, $\bullet_L$ and $\bullet_{\mathbb{R}}$ are linear in both arguments.  
**FL** `@[simp] lemma integral_smul_right (c : ℝ) (V : SimpleProcess E 𝓕) (X : ι → Ω → F) : integral B V (c • X) = c • integral B V X`

B (ergodic-theory, connected_dense_or_cyclic): **NL** Let \(\operatorname{catLift}:\R^2\to\R^2\) ( ) be the linear lift of the cat map to the universal cover --- the continuous linear map with matrix \(M\), which genuinely lifts \(\operatorname{catTorus}\): the covering projection \(\R^2\to\mathbb{T}^2\) satisfies \(\pi\circ\operatorname{catLift} = \operatorname{catTorus}\circ\pi\) ( ). Its derivative cocycle in the sense of \Cref{derivativeCocycle} is the constant matrix \(M\) at every point ( ), and the top Lyapunov exponent of this \emph{gen ...  
**FL** `/-- **The covering projection intertwines the lift with the cat map: `mk ∘ catLift = catTorus ∘ mk`.** The universal-cover projection `coverProj : ℝ² → 𝕋²` conjugates the genuine ℝ²-linear lift `catLift` into the genuine toral automorphism `catTorus`. This is the formal content behind `catLift` being a *lift* of `catTorus` (asserted only in prose until now): the two maps share the same derivative everywhere because the covering projection is a local diffeomorphism with identity derivative. - ...`

Label: ________

## 40. boundary_uncertain

A (metriclearning, dependency_chain): **NL** For each $\fp \in \fP$, we have $$ T_{\fp}^* g = \mathbf{1}_{B(\pc(\fp), 5D^{\ps(\fp)})} T_{\fp}^* \mathbf{1}_{\scI(\fp)} g\,. $$ For each $\fu \in \fU$ and each $\fp \in \fT(\fu)$, we have $$ T_{\fp}^* g = \mathbf{1}_{\scI(\fu)} T_{\fp}^* \mathbf{1}_{\scI(\fu)} g\,. $$  
**FL** `/-- Part 1 of Lemma 7.4.1. Todo: update blueprint with precise properties needed on the function. -/ lemma adjoint_tile_support1 : adjointCarleson p f = (ball (𝔠 p) (5 * D ^ 𝔰 p)).indicator (adjointCarleson p ((𝓘 p : Set X).indicator f)) := by rw [adjoint_eq_adjoint_indicator E_subset_𝓘]; ext x rcases eq_or_ne (adjointCarleson p ((𝓘 p : Set X).indicator f) x) 0 with h0 | hn · exact (indicator_apply_eq_self.mpr fun _ ↦ h0).symm refine (indicator_of_mem ?_ _).symm obtain ⟨y, my, Ky⟩ : ∃ y ∈ 𝓘  ...`

B (ergodic-theory, dependency_chain): **NL** For a Hölder \(\varphi\) (\(0 < r\le 1\)) on the two-sided full shift, \(\varphi\) is a Hölder coboundary for the bilateral shift iff all its periodic Birkhoff sums vanish. The dense forward orbit is (the one-sided rich point placed on the non-negative axis, padded on the negative axis).  
**FL** `/-- **Dense forward orbit.** Over any nonempty encodable alphabet the two-sided full shift has a point whose forward `biShiftMap`-orbit is dense for the θ-ultrametric. Cylinder-visiting (`exists_orbit_mem_symCyl`) is turned into metric density through the cylinder ↔ ball dictionary `mem_symCyl_iff_distZ_le`. -/ theorem exists_denseRange_biShiftMap_orbit : ∃ x₀ : BiShift α₀, DenseRange fun n : ℕ => biShiftMap^[n] x₀`

Label: ________

## 41. likely_different

A (metriclearning, dependency_chain): **NL** For each $I \in \mathcal{D}$, it holds that \bigcup_{z \in \mathcal{Z}(I)} B_{I^\circ}(z, 0.7)\subset \bigcup_{\fp \in \fP(I)} \Omega_1(\fp)\,. For every $\fp \in \fP$, it holds that B_{\fp}(\fcc(\fp), 0.3) \subset \Omega_1(\fp) \subset B_{\fp}(\fcc(\fp), 0.7)\,.  
**FL** `set_option backward.isDefEq.respectTransparency false in /-- Equation (4.2.5) -/ lemma iUnion_ball_subset_iUnion_Ω₁ : ⋃ z ∈ 𝓩 I, ball_{I} z C4_2_1 ⊆ ⋃ f : 𝓩 I, Ω₁ ⟨I, f⟩ := by rw [iUnion₂_subset_iff]; intro z mz (ϑ : Θ X) mϑ set f := Finite.equivFin (𝓩 I) with hf by_cases h : ∃ y ∈ 𝓩 I, ϑ ∈ ball_{I} y C𝓩 · obtain ⟨z', mz', hz'⟩ := h exact subset_iUnion_of_subset _ subset_rfl (ball_subset_Ω₁ ⟨I, ⟨z', mz'⟩⟩ hz') · let L := {k : Fin (Nat.card (𝓩 I)) | ϑ ∈ ball_{I} (f.symm k).1 C4_2_1} have Ln : ...`

B (ergodic-theory, no_internal_dependencies): **NL** The block inclusions satisfy the Kraus completeness / trace-preservation relation on the full \(A\otimes B\) space, \[ \sum_{j\in n_B} E_j^{*}E_j \;=\; 1, \qquad \sum_{i\in n_A} F_i^{*}F_i \;=\; 1. \] The left analogue is \texttt{sum\_conjTranspose\_mul\_krausInclusionLeft}.  
**FL** `/-- Completeness / trace-preservation relation: `∑ᵢ Eᵢᴴ Eᵢ = 1` on the full `A ⊗ B` space. -/ theorem sum_conjTranspose_mul_krausInclusionLeft : ∑ i : nA, (krausInclusionLeft i)ᴴ * krausInclusionLeft i = (1 : Matrix (nA × nB) (nA × nB) ℂ)`

Label: ________

## 42. likely_different

A (metriclearning, disconnected_with_dependencies): **NL** For each $-S\le k\le S$ and $1\le j\le 3$ the following holds. If $j\neq 2$ and for some $x\in X$ and $y_1,y_2\in Y_k$ we have x\in I_j(y_1,k)\cap I_j(y_2,k), then $y_1=y_2$. If $j\neq 1$, then B(o, 4D^S-2D^k)\subset \bigcup_{y\in Y_k} I_j(y,k)\, . We have for each $y\in Y_k$, B(y,\frac 12 D^k) \subset I_3(y,k)\subset B(y,4D^k).  
**FL** `lemma I3_prop_3_1 {k : ℤ} (hk : -S ≤ k) (y : Yk X k) : ball (y : X) (2⁻¹ * D ^ k) ⊆ I3 hk y := by rw [I3, I1] apply subset_trans _ subset_union_left by_cases hk_s : k = -S · rw [dif_pos hk_s] subst hk_s apply ball_subset_ball nth_rw 2 [← one_mul (D ^ (-S : ℤ) : ℝ)] gcongr; norm_num · rw [dif_neg hk_s] simp only [mem_preimage] have : (y : X) ∈ ball o (4 * D ^ S - D ^ k : ℝ) := Yk_subset k y.property have : ball (y : X) (2⁻¹ * D ^ k) ⊆ ⋃ (y' : Yk X (k - 1)), I3 (I_induction_proof hk hk_s) y' : ...`

B (ergodic-theory, no_internal_dependencies): **NL** Both partial traces are genuine sums of Kraus conjugations: \[ \Tr_B M \;=\; \sum_{j\in n_B} E_j\,M\,E_j^{*}, \qquad \Tr_A M \;=\; \sum_{i\in n_A} F_i\,M\,F_i^{*}. \] The left analogue is \texttt{partialTraceLeft\_eq\_kraus}.  
**FL** `/-- Literal explicit-Kraus form of the right partial trace. -/ theorem partialTraceRight_eq_kraus (M : Matrix (nA × nB) (nA × nB) ℂ) : partialTraceRight M = ∑ j : nB, krausInclusionRight j * M * (krausInclusionRight j)ᴴ`

Label: ________

## 43. likely_different

A (metriclearning, dependency_chain): **NL** Let $(\fU, \fT)$ be an $n$-forest. Then there exists a decomposition $$ \fU = \dot{\bigcup_{1 \le j \le 2^n}} \fU_j $$ such that for all $j = 1, \dotsc, 2^n$ the pair $(\fU_j, \fT|_{\fU_j})$ is an $n$-row.  
**FL** `/-- Part of Lemma 7.7.1 -/ @[simp] lemma biUnion_rowDecomp : ⋃ j < 2 ^ n, t.rowDecomp j = (t : Set (𝔓 X)) := by apply subset_antisymm · simp_rw [iUnion_subset_iff,rowDecomp_𝔘_eq] exact fun i _ => rowDecomp_𝔘_subset_forest t i · rw [← diff_eq_empty] exact eq_empty_of_forall_stackSize_zero _ fun x => Nat.eq_zero_of_le_zero ((Nat.sub_self _).symm ▸ remainder_stackSize_le t (2 ^ n) x)`

B (ergodic-theory, connected_dense_or_cyclic): **NL** Let \(\operatorname{catLift}:\R^2\to\R^2\) ( ) be the linear lift of the cat map to the universal cover --- the continuous linear map with matrix \(M\), which genuinely lifts \(\operatorname{catTorus}\): the covering projection \(\R^2\to\mathbb{T}^2\) satisfies \(\pi\circ\operatorname{catLift} = \operatorname{catTorus}\circ\pi\) ( ). Its derivative cocycle in the sense of \Cref{derivativeCocycle} is the constant matrix \(M\) at every point ( ), and the top Lyapunov exponent of this \emph{gen ...  
**FL** `/-- **The covering projection intertwines the lift with the cat map: `mk ∘ catLift = catTorus ∘ mk`.** The universal-cover projection `coverProj : ℝ² → 𝕋²` conjugates the genuine ℝ²-linear lift `catLift` into the genuine toral automorphism `catTorus`. This is the formal content behind `catLift` being a *lift* of `catTorus` (asserted only in prose until now): the two maps share the same derivative everywhere because the covering projection is a local diffeomorphism with identity derivative. - ...`

Label: ________

## 44. likely_different

A (brownian-motion, dependency_chain): **NL** The covariance matrix of a finite measure $\mu$ with finite second moment on a finite dimensional inner product space $E$ is the positive semidefinite matrix $\Sigma_\mu$ such that for $u, v \in E$, \langle u, \Sigma_\mu v\rangle = \mu[\langle u, x - m_\mu \rangle \langle x - m_\mu, v \rangle] \: . This is the covariance bilinear form $C'_\mu(u, v)$, as a matrix.  
**FL** `/-- Covariance matrix of a measure on a finite dimensional inner product space. -/ noncomputable def covMatrix (μ : Measure E) : Matrix (Fin (Module.finrank ℝ E)) (Fin (Module.finrank ℝ E)) ℝ`

B (metriclearning, no_internal_dependencies): **NL** Assume that \eqref{two-sided-Hr-bound-assumption} holds. Let $0<r\le R$ and $x\in X$. Let $g:X\to\C$ be a bounded measurable function supported on a set of finite measure. Then the measure $|F_1|$ of the set $F_1$ of all $x'\in B(x,\frac {R} 4)$ such that |T_rg(x')|> 4 M(T_rg)(x) is less than or equal to $\mu(B(x,\frac{R}{4}))/4$. Moreover, the measure $|F_2|$ of the set $F_2$ of all $x'\in B(x,\frac {R} 4)$ such that |T_r(g\mathbf{1}_{B(x,\frac {R} 2)})(x')| > 2^{a^3 + 20a + 2} Mg(x) is les ...  
**FL** `/-- Part 2 of Lemma 10.1.4 about `F₂`. -/ theorem cotlar_set_F₂ (ha : 4 ≤ a) (hr : 0 < r) (hR : r ≤ R) (hT : ∀ r > 0, HasBoundedStrongType (czOperator K r) 2 2 volume volume (C_Ts a)) {g : X → ℂ} (hg : BoundedFiniteSupport g) : volume.restrict (ball x (R / 4)) {x' | C10_1_4 a * globalMaximalFunction volume 1 g x < ‖czOperator K r ((ball x (R / 2)).indicator g) x'‖ₑ } ≤ volume (ball x (R / 4)) / 4 := by by_cases hMzero : globalMaximalFunction volume 1 g x = 0 · apply le_of_eq_of_le _ zero_le  ...`

Label: ________

## 45. likely_different

A (metriclearning, dependency_chain): **NL** For each $\fp \in \fP$, we have $$ T_{\fp}^* g = \mathbf{1}_{B(\pc(\fp), 5D^{\ps(\fp)})} T_{\fp}^* \mathbf{1}_{\scI(\fp)} g\,. $$ For each $\fu \in \fU$ and each $\fp \in \fT(\fu)$, we have $$ T_{\fp}^* g = \mathbf{1}_{\scI(\fu)} T_{\fp}^* \mathbf{1}_{\scI(\fu)} g\,. $$  
**FL** `/-- Part 2 of Lemma 7.4.1. Todo: update blueprint with precise properties needed on the function. -/ lemma adjoint_tile_support2 (hu : u ∈ t) (hp : p ∈ t u) : adjointCarleson p f = (𝓘 u : Set X).indicator (adjointCarleson p ((𝓘 u : Set X).indicator f)) := by rw [← adjoint_eq_adjoint_indicator (E_subset_𝓘.trans (t.smul_four_le hu hp).1.1), adjoint_tile_support1, indicator_indicator, ← right_eq_inter.mpr] exact (ball_subset_ball (by gcongr; norm_num)).trans (t.ball_subset hu hp)`

B (ergodic-theory, no_internal_dependencies): **NL** The block inclusions satisfy the Kraus completeness / trace-preservation relation on the full \(A\otimes B\) space, \[ \sum_{j\in n_B} E_j^{*}E_j \;=\; 1, \qquad \sum_{i\in n_A} F_i^{*}F_i \;=\; 1. \] The left analogue is \texttt{sum\_conjTranspose\_mul\_krausInclusionLeft}.  
**FL** `/-- Completeness / trace-preservation relation: `∑ᵢ Eᵢᴴ Eᵢ = 1` on the full `A ⊗ B` space. -/ theorem sum_conjTranspose_mul_krausInclusionLeft : ∑ i : nA, (krausInclusionLeft i)ᴴ * krausInclusionLeft i = (1 : Matrix (nA × nB) (nA × nB) ℂ)`

Label: ________

## 46. likely_different

A (brownian-motion, no_internal_dependencies): **NL** Let $T$ be a time domain and let $\sigma, \tau$ be functions $\Omega \to T \cup \{\infty\}$. We define [\![\sigma, \tau]\!] &= \{(t, \omega) \in T \times \Omega \mid \sigma(\omega) \le t \le \tau(\omega)\} \:, \\ [\![\sigma, \tau[\![ &= \{(t, \omega) \in T \times \Omega \mid \sigma(\omega) \le t < \tau(\omega)\} \:, \\ ]\!]\sigma, \tau]\!] &= \{(t, \omega) \in T \times \Omega \mid \sigma(\omega) < t \le \tau(\omega)\} \:, \\ ]\!]\sigma, \tau[\![ &= \{(t, \omega) \in T \times \Omega \mid \sig ...  
**FL** `/-- The open stochastic interval `]]σ, τ[[ = {(t, ω) | σ ω < t < τ ω}`. -/ def stochIoo (σ τ : Ω → WithTop ι) : Set (ι × Ω)`

B (ergodic-theory, no_internal_dependencies): **NL** The doubling map is continuous, the circle compact, the closing is \Cref{thm:livsic-doubling-closing}, and the dense orbit is \Cref{thm:livsic-ergodic-dense} applied to the ergodicity of the doubling map for Haar measure ( ). Non-vacuity: the constant \(1\) is not a coboundary ( ), its sum at the fixed point \(0\) being \(1\ne 0\).  
**FL** `/-- **The doubling map has a dense forward orbit.** The doubling map is ergodic for the Haar measure on the circle (`ergodic_doublingMap`), an open-positive probability measure on a second-countable space, so `ergodic_exists_denseRange_iterate` yields a point with dense forward orbit. -/ theorem exists_denseRange_doublingMap_orbit : ∃ x₀ : UnitAddCircle, DenseRange fun n : ℕ => doublingMap^[n] x₀`

Label: ________

## 47. likely_different

A (brownian-motion, no_internal_dependencies): **NL** Let $T$ be a time domain and let $\sigma, \tau$ be functions $\Omega \to T \cup \{\infty\}$. We define [\![\sigma, \tau]\!] &= \{(t, \omega) \in T \times \Omega \mid \sigma(\omega) \le t \le \tau(\omega)\} \:, \\ [\![\sigma, \tau[\![ &= \{(t, \omega) \in T \times \Omega \mid \sigma(\omega) \le t < \tau(\omega)\} \:, \\ ]\!]\sigma, \tau]\!] &= \{(t, \omega) \in T \times \Omega \mid \sigma(\omega) < t \le \tau(\omega)\} \:, \\ ]\!]\sigma, \tau[\![ &= \{(t, \omega) \in T \times \Omega \mid \sig ...  
**FL** `/-- The closed stochastic interval `[[σ, τ]] = {(t, ω) | σ ω ≤ t ≤ τ ω}`. -/ def stochIcc (σ τ : Ω → WithTop ι) : Set (ι × Ω)`

B (metriclearning, disconnected_with_dependencies): **NL** For each $-S\le k\le S$ and $1\le j\le 3$ the following holds. If $j\neq 2$ and for some $x\in X$ and $y_1,y_2\in Y_k$ we have x\in I_j(y_1,k)\cap I_j(y_2,k), then $y_1=y_2$. If $j\neq 1$, then B(o, 4D^S-2D^k)\subset \bigcup_{y\in Y_k} I_j(y,k)\, . We have for each $y\in Y_k$, B(y,\frac 12 D^k) \subset I_3(y,k)\subset B(y,4D^k).  
**FL** `lemma I3_prop_3_1 {k : ℤ} (hk : -S ≤ k) (y : Yk X k) : ball (y : X) (2⁻¹ * D ^ k) ⊆ I3 hk y := by rw [I3, I1] apply subset_trans _ subset_union_left by_cases hk_s : k = -S · rw [dif_pos hk_s] subst hk_s apply ball_subset_ball nth_rw 2 [← one_mul (D ^ (-S : ℤ) : ℝ)] gcongr; norm_num · rw [dif_neg hk_s] simp only [mem_preimage] have : (y : X) ∈ ball o (4 * D ^ S - D ^ k : ℝ) := Yk_subset k y.property have : ball (y : X) (2⁻¹ * D ^ k) ⊆ ⋃ (y' : Yk X (k - 1)), I3 (I_induction_proof hk hk_s) y' : ...`

Label: ________

## 48. likely_different

A (brownian-motion, dependency_chain): **NL** The covariance matrix of a finite measure $\mu$ with finite second moment on a finite dimensional inner product space $E$ is the positive semidefinite matrix $\Sigma_\mu$ such that for $u, v \in E$, \langle u, \Sigma_\mu v\rangle = \mu[\langle u, x - m_\mu \rangle \langle x - m_\mu, v \rangle] \: . This is the covariance bilinear form $C'_\mu(u, v)$, as a matrix.  
**FL** `/-- Covariance matrix of a measure on a finite dimensional inner product space. -/ noncomputable def covMatrix (μ : Measure E) : Matrix (Fin (Module.finrank ℝ E)) (Fin (Module.finrank ℝ E)) ℝ`

B (metriclearning, no_internal_dependencies): **NL** For each $1 \le j \le 2^n$ and each bounded $g$ supported on $G$ we have \left\| T_{\mathfrak{R}_j}^*g \right\|_2 \le 2^{182a^3} 2^{-n/2} \|g\|_2 and \left\| \mathbf{1}_F T_{\mathfrak{R}_j}^*g \right\|_2 \le 2^{283a^3} 2^{-n/2} \dens_2(\bigcup_{\fu\in \fU}\fT(\fu))^{1/2} \|g\|_2\,.  
**FL** `lemma indicator_row_bound (hg : BoundedCompactSupport g) (h2g : support g ⊆ G) : eLpNorm (F.indicator (adjointCarlesonRowSum t j g)) 2 volume ≤ C7_7_2_2 a n * dens₂ (⋃ u ∈ t, t u) ^ (2 : ℝ)⁻¹ * eLpNorm g 2 volume := by refine row_bound_common hg measurableSet_F fun u mu ↦ ?_ calc _ ≤ C7_3_1_2 a * dens₁ (t u) ^ (2 : ℝ)⁻¹ * dens₂ (t u) ^ (2 : ℝ)⁻¹ * eLpNorm ((𝓘 u : Set X).indicator g) 2 := by apply indicator_adjoint_tree_estimate (hg.indicator coeGrid_measurable) · rw [support_indicator]; exac ...`

Label: ________

## 49. likely_different

A (brownian-motion, no_internal_dependencies): **NL** A countable intersection of $F$-analytic sets is $F$-analytic.  
**FL** `lemma IsPavingAnalytic.iInter {s : ℕ → Set 𝓧} (hs : ∀ n, IsPavingAnalytic p (s n)) : IsPavingAnalytic p (⋂ n, s n)`

B (ergodic-theory, dependency_chain): **NL** Writing \(\langle n\rangle = \max\{1, \abs{n_0}, \abs{n_1}\}\) for the Japanese bracket of a frequency \(n\in\Z^2\) ( ), a function \(f:\mathbb{T}^2\to\C\) lies in \(\mathcal C_s = \operatorname{FourierDecay} s\) when its multivariate Fourier coefficients decay at least like \(\langle n\rangle^{-s}\): \(\ \norm{\hat f(n)} \le K\,\langle n\rangle^{-s}\) for some constant \(K\). Every character \(\texttt{mFourier}\,m\) lies in every class ( , its coefficients a Kronecker delta), and the class  ...  
**FL** `/-- **Trigonometric polynomials lie in every class.** A finite `ℂ`-linear combination of characters is in `FourierDecay sExp` for every `sExp`. Proved by induction on the index set, using closure under scalar multiples and integrable sums. -/ theorem fourierDecay_finsetSum {ι : Type*} (sExp : ℝ) (s : Finset ι) (c : ι → ℂ) (m : ι → Fin 2 → ℤ) : FourierDecay sExp (fun x => ∑ i ∈ s, c i • mFourier (m i) x)`

Label: ________

## 50. likely_different

A (metriclearning, no_internal_dependencies): **NL** Each of the sets $\fL_1(k,n,j,l)$ and $\fL_3(k,n,j,l)$ is an antichain.  
**FL** `/-- Part of Lemma 5.5.4 -/ lemma antichain_L3 : IsAntichain (· ≤ ·) (𝔏₃ (X := X) k n j l) := isAntichain_maxLayer`

B (ergodic-theory, no_internal_dependencies): **NL** The doubling map is continuous, the circle compact, the closing is \Cref{thm:livsic-doubling-closing}, and the dense orbit is \Cref{thm:livsic-ergodic-dense} applied to the ergodicity of the doubling map for Haar measure ( ). Non-vacuity: the constant \(1\) is not a coboundary ( ), its sum at the fixed point \(0\) being \(1\ne 0\).  
**FL** `/-- **The doubling map has a dense forward orbit.** The doubling map is ergodic for the Haar measure on the circle (`ergodic_doublingMap`), an open-positive probability measure on a second-countable space, so `ergodic_exists_denseRange_iterate` yields a point with dense forward orbit. -/ theorem exists_denseRange_doublingMap_orbit : ∃ x₀ : UnitAddCircle, DenseRange fun n : ℕ => doublingMap^[n] x₀`

Label: ________

## 51. likely_different

A (metriclearning, no_internal_dependencies): **NL** For each $\mathfrak{S} \subset \fP$, we have \bigcup_{I \in \mathcal{D}} I = \dot{\bigcup_{J \in \mathcal{J}(\mathfrak{S})}} J and \bigcup_{I \in \mathcal{D}} I = \dot{\bigcup_{L \in \mathcal{L}(\mathfrak{S})}} L\,.  
**FL** `/-- Part of Lemma 7.1.2 -/ @[simp] lemma biUnion_𝓙 : ⋃ J ∈ 𝓙 𝔖, J = ⋃ I : Grid X, (I : Set X) := by classical refine subset_antisymm (iUnion₂_subset_iUnion ..) fun x mx ↦ ?_ simp_rw [mem_iUnion] at mx ⊢; obtain ⟨I, mI⟩ := mx obtain ⟨J, sJ, mJ⟩ := Grid.exists_containing_subcube _ ⟨le_rfl, scale_mem_Icc.1⟩ mI have : J ∈ (𝓙₀ 𝔖).toFinset := by rw [mem_toFinset]; left; exact sJ obtain ⟨M, lM, maxM⟩ := (𝓙₀ 𝔖).toFinset.exists_le_maximal this simp_rw [mem_toFinset] at maxM use M, maxM, (Grid.le_def. ...`

B (ergodic-theory, no_internal_dependencies): **NL** For every \(\alpha>0\) the two-sided full shift \(\tilde\sigma\) is \(2\)-Lipschitz ( ) and satisfies \(\texttt{ExpClosing}\,\tilde\sigma\,\alpha\,1\,K\) with \(K = 2/(1 - (1/2)^{\alpha})\) --- twice the one-sided constant.  
**FL** `/-- **The two-sided left shift is `2`-Lipschitz** for the θ-ultrametric. If `biShiftMap x` and `biShiftMap y` first differ at index `j`, then `x, y` differ at `j + 1`, and `|j + 1| ≤ |j| + 1`, so the first-difference index grows by at most one and the distance by at most the factor `2`. -/ theorem lipschitzWith_two_biShiftMap : LipschitzWith 2 (biShiftMap (α₀ := α₀))`

Label: ________

## 52. likely_different

A (brownian-motion, no_internal_dependencies): **NL** A countable union of $F$-analytic sets is $F$-analytic.  
**FL** `lemma IsPavingAnalytic.iUnion {s : ℕ → Set 𝓧} (hs : ∀ n, IsPavingAnalytic p (s n)) : IsPavingAnalytic p (⋃ n, s n)`

B (metriclearning, dependency_chain): **NL** For each $\fp \in \fP$, we have $$ T_{\fp}^* g = \mathbf{1}_{B(\pc(\fp), 5D^{\ps(\fp)})} T_{\fp}^* \mathbf{1}_{\scI(\fp)} g\,. $$ For each $\fu \in \fU$ and each $\fp \in \fT(\fu)$, we have $$ T_{\fp}^* g = \mathbf{1}_{\scI(\fu)} T_{\fp}^* \mathbf{1}_{\scI(\fu)} g\,. $$  
**FL** `/-- Part 2 of Lemma 7.4.1. Todo: update blueprint with precise properties needed on the function. -/ lemma adjoint_tile_support2 (hu : u ∈ t) (hp : p ∈ t u) : adjointCarleson p f = (𝓘 u : Set X).indicator (adjointCarleson p ((𝓘 u : Set X).indicator f)) := by rw [← adjoint_eq_adjoint_indicator (E_subset_𝓘.trans (t.smul_four_le hu hp).1.1), adjoint_tile_support1, indicator_indicator, ← right_eq_inter.mpr] exact (ball_subset_ball (by gcongr; norm_num)).trans (t.ball_subset hu hp)`

Label: ________

## 53. likely_different

A (metriclearning, dependency_chain): **NL** Let $\mfa\in\Mf$ and {$N$} be an integer. Let $\fp_{\mfa}$ be a tile with $\mfa\in B_{\fp_{\mfa}}(\fcc(\fp_{\mfa}), 2^{N+1})$. Then we have \sum_{\fp\in\mathfrak{A}_{\mfa,N}: \ps(\fp_{\mfa})<\ps(\fp)}\mu(E(\fp)\cap G \cap \scI(\fp_{\mfa})) \le \mu (E_2(2^{N+3},\fp_{\mfa})) \, .  
**FL** `open Classical in /-- Lemma 6.3.3. -/ lemma local_antichain_density {𝔄 : Set (𝔓 X)} (h𝔄 : IsAntichain (· ≤ ·) 𝔄) (ϑ : Θ X) (N : ℕ) {p' : 𝔓 X} (hp' : ϑ ∈ ball_(p') (𝒬 p') (2 ^ (N + 1))) : ∑ p ∈ 𝔄_aux 𝔄 ϑ N with 𝔰 p' < 𝔰 p, volume (E p ∩ G ∩ 𝓘 p') ≤ volume (E₂ (2 ^ (N + 3)) p') := by rw [← MeasureTheory.measure_biUnion_finset _ (fun _ _ ↦ MeasurableSet.inter (measurableSet_E.inter measurableSet_G) coeGrid_measurable)] · apply measure_mono simp only [Finset.mem_filter, iUnion_subset_iff, and_im ...`

B (ergodic-theory, no_internal_dependencies): **NL** Over an alphabet \(\Fin l\) with a reserved sentinel letter \(s\), any finite name set with \(\#\mathrm{Name} \le (l-1)^m\) admits an injection \(\mathrm{enc} : \mathrm{Name} \hookrightarrow \mathrm{List}(\Fin l)\) into blocks of length \(m+1\), each containing the sentinel exactly once (at its end). The blocks form a prefix-free family, so arbitrary concatenations are uniquely decodable ( ); when \(e^{N(h+\varepsilon)} < k^{N}\), the good names of \Cref{exists_cover_names_card_le} embed int ...  
**FL** `/-- **Unique decodability of the sentinel code (the C3 deliverable).** The stream encoding `sentinelEncodeList s emb` is **injective**: distinct sequences of names produce distinct code streams. This is the prefix-free / comma-free property that lets a decoder reconstruct the sequence of blocks — hence the sequence of names — from the raw `Fin l`-stream alone. The proof recurses: the maximal non-sentinel prefix recovers the first block's data (`takeWhile_sentinelEncode_append`, giving the fi ...`

Label: ________

## 54. likely_different

A (brownian-motion, no_internal_dependencies): **NL** The elementary stochastic integrals $\bullet_B$, $\bullet_L$ and $\bullet_{\mathbb{R}}$ are linear in both arguments.  
**FL** `@[simp] lemma integral_add_right (V : SimpleProcess E 𝓕) (X Y : ι → Ω → F) : integral B V (X + Y) = integral B V X + integral B V Y`

B (ergodic-theory, no_internal_dependencies): **NL** For the suspension flow of \(\operatorname{catTorus}\) under the unit roof \(\tau\equiv 1\), a flow observable \(F\) that is \(\operatorname{embDist}\)-Hölder (\(0 < r\le 1\)) and bounded, with interval-integrable fibre restrictions, is a \emph{Hölder} flow coboundary iff every periodic Birkhoff sum of its induced base observable vanishes --- equivalently ( ) iff every closed-orbit integral of \(F\) vanishes.  
**FL** `/-- **Flow-native form** of `livsic_catSuspensionHolderFlow`: the obstruction is phrased as the vanishing of every closed-orbit integral of `F` (period `birkhoffSum catTorus catRoof n p = n` for the unit roof). Obtained from the abstract `livsic_holderFlow_constRoof_orbitIntegral`. -/ theorem livsic_catSuspensionHolderFlow_orbitIntegral {CF rr : ℝ≥0} (hrr0 : 0 < rr) (hrr1 : rr ≤ 1) (F : SuspensionSpace catTorusEquiv measurable_catRoof → ℝ) (hF : ∀ p q, |F p - F q| ≤ (CF : ℝ) * embDist catTor ...`

Label: ________

## 55. likely_different

A (brownian-motion, no_internal_dependencies): **NL** The elementary stochastic integrals $\bullet_B$, $\bullet_L$ and $\bullet_{\mathbb{R}}$ are linear in both arguments.  
**FL** `@[simp] lemma integral_sub_right (V : SimpleProcess E 𝓕) (X Y : ι → Ω → F) : integral B V (X - Y) = integral B V X - integral B V Y`

B (metriclearning, no_internal_dependencies): **NL** We have for all $x\in G\setminus G'$ \sum_{\fp\in \fP}T_{\fp} f(x)= \sum_{s=\sigma_1(x)}^{\sigma_2(x)} \int K_{s}(x,y) f(y) e(\tQ(x)(y)-\tQ(x)(x))\, d\mu(y).  
**FL** `/-- Lemma 4.0.3 -/ theorem tile_sum_operator {G' : Set X} {f : X → ℂ} {x : X} (hx : x ∈ G \ G') : ∑ (p : 𝔓 X), carlesonOn p f x = ∑ s ∈ Icc (σ₁ x) (σ₂ x), ∫ y, Ks s x y * f y * exp (I * (Q x y - Q x x)) := by classical rw [𝔓_biUnion, Finset.sum_biUnion]; swap · exact fun s _ s' _ hss' A hAs hAs' p pA ↦ False.elim <| hss' (𝔰_eq (hAs pA) ▸ 𝔰_eq (hAs' pA)) rw [← (Icc (-S : ℤ) S).toFinset.sum_filter_add_sum_filter_not (fun s ↦ s ∈ Icc (σ₁ x) (σ₂ x))] rw [Finset.sum_eq_zero sum_eq_zero_of_notMem_ ...`

Label: ________

## 56. likely_different

A (metriclearning, no_internal_dependencies): **NL** For all bounded $g$ supported on $G$ we have that $$ \left\| \sum_{\fp \in \fT(\fu)} T_{\fp}^* g\right\|_2 \le 2^{181a^3} \dens_1(\fT(\fu))^{1/2} \|g\|_2\,, $$ $$ \left\| \mathbf{1}_F \sum_{\fp \in \fT(\fu)} T_{\fp}^* g\right\|_2 \le 2^{282a^3} \dens_1(\fT(\fu))^{1/2} \dens_2(\fT(\fu))^{1/2} \|g\|_2\,. $$  
**FL** `/-- Part 1 of Lemma 7.4.2. -/ lemma adjoint_tree_estimate (hg : BoundedCompactSupport g) (h2g : support g ⊆ G) (hu : u ∈ t) : eLpNorm (adjointCarlesonSum (t u) g) 2 volume ≤ C7_3_1_1 a * dens₁ (t u) ^ (2 : ℝ)⁻¹ * eLpNorm g 2 volume := by by_cases h : eLpNorm (adjointCarlesonSum (t u) g) 2 = 0 · rw [h]; exact zero_le have bcs : BoundedCompactSupport (adjointCarlesonSum (t u) g) := hg.adjointCarlesonSum rw [← ENNReal.mul_le_mul_iff_left h (bcs.memLp 2).eLpNorm_ne_top, ← sq, eLpNorm_two_eq_enor ...`

B (ergodic-theory, no_internal_dependencies): **NL** For the suspension flow of \(\operatorname{catTorus}\) under the unit roof \(\tau\equiv 1\), a flow observable \(F\) that is \(\operatorname{embDist}\)-Hölder (\(0 < r\le 1\)) and bounded, with interval-integrable fibre restrictions, is a \emph{Hölder} flow coboundary iff every periodic Birkhoff sum of its induced base observable vanishes --- equivalently ( ) iff every closed-orbit integral of \(F\) vanishes.  
**FL** `/-- **Flow-native form** of `livsic_catSuspensionHolderFlow`: the obstruction is phrased as the vanishing of every closed-orbit integral of `F` (period `birkhoffSum catTorus catRoof n p = n` for the unit roof). Obtained from the abstract `livsic_holderFlow_constRoof_orbitIntegral`. -/ theorem livsic_catSuspensionHolderFlow_orbitIntegral {CF rr : ℝ≥0} (hrr0 : 0 < rr) (hrr1 : rr ≤ 1) (F : SuspensionSpace catTorusEquiv measurable_catRoof → ℝ) (hF : ∀ p q, |F p - F q| ≤ (CF : ℝ) * embDist catTor ...`

Label: ________

## 57. likely_different

A (metriclearning, dependency_chain): **NL** Let $\fu_1 \ne \fu_2 \in \fU$ with $\scI(\fu_1) \subset \scI(\fu_2)$. If $\fp \in \fT(\fu_1) \cup \fT(\fu_2)$ with $\scI(\fp) \cap \scI(\fu_1) \ne \emptyset$, then $\fp \in \mathfrak{S}$. In particular, we have $\fT(\fu_1) \subset \mathfrak{S}$.  
**FL** `/-- Part 1 of Lemma 7.4.7. -/ lemma overlap_implies_distance (hu₁ : u₁ ∈ t) (hu₂ : u₂ ∈ t) (hu : u₁ ≠ u₂) (h2u : 𝓘 u₁ ≤ 𝓘 u₂) (hp : p ∈ t u₁ ∪ t u₂) (hpu₁ : ¬Disjoint (𝓘 p : Set X) (𝓘 u₁)) : p ∈ 𝔖₀ t u₁ u₂ := by simp_rw [𝔖₀, mem_setOf, hp, true_and] wlog plu₁ : 𝓘 p ≤ 𝓘 u₁ generalizing p · have u₁lp : 𝓘 u₁ ≤ 𝓘 p := (le_or_ge_or_disjoint.resolve_left plu₁).resolve_right hpu₁ obtain ⟨p', mp'⟩ := t.nonempty hu₁ have p'lu₁ : 𝓘 p' ≤ 𝓘 u₁ := (t.smul_four_le hu₁ mp').1 obtain ⟨c, mc⟩ := (𝓘 p').nonem ...`

B (ergodic-theory, no_internal_dependencies): **NL** For \(f\in\mathcal C_s\) the rescaled Birkhoff variance converges to the Green--Kubo variance, \[ \frac1n\operatorname{Var}\Bigl(\sum_{k<n} f\circ\operatorname{catTorus}^{[k]}\Bigr) \;\longrightarrow\; \sigma^2 = \rho(0) + 2\sum_{k\ge 0}\rho(k+1) \;\ge\; 0, \] together with a linear variance bound \(\operatorname{Var}(S_n)\le B\,n\) ( ).  
**FL** `/-- **Green–Kubo for the Fourier-decay class.** For `f : C(𝕋², ℝ)` with `FourierDecay s` complexification (`s > 2`), the rescaled Birkhoff variance converges to the Green–Kubo variance `σ² = ρ(0) + 2∑ₖ ρ(k+1)`. -/ theorem catGreenKubo_fourierDecay {s : ℝ} (hs : 2 < s) (f : C(T2, ℝ)) (hf : FourierDecay s (fun t => (f t : ℂ))) : Tendsto (fun n => variance (birkhoffSum catTorus (⇑f) n) volume / (n : ℝ)) atTop (𝓝 (catSigmaSq (⇑f)))`

Label: ________

## 58. likely_different

A (metriclearning, no_internal_dependencies): **NL** Let $0<r<1$. Let $N$ be the smallest integer larger than $\frac 1r$. There is a $2\pi$-periodic continuous function ${L'}$ on $\R$ that satisfies for all $0\le x\le 2\pi$ and all $2\pi$-periodic bounded measurable functions $f$ on $\R$ L_Nf(x)=\frac 1{2\pi}\int_{0}^{2\pi}f(y) {L'}(x-y)\, dy\,. Moreover, for all $-\pi \le x \le \pi$, \left|L'(x)-\mathbf{1}_{\{y:\, r<|y|<1\}} \kappa(x)\right|\le 12 k_r(x)\, .  
**FL** `/-- Lemma 11.3.5, part 3. -/ lemma approxHilbertTransform_eq_dirichletApprox {f : ℝ → ℂ} (hf : MemLp f ∞ volume) {n : ℕ} {x : ℝ} : approxHilbertTransform n f x = (2 * π)⁻¹ * ∫ y in (0)..2 * π, f y * dirichletApprox n (x - y) := by simp only [approxHilbertTransform, Finset.mul_sum, mul_inv_rev, ofReal_mul, ofReal_inv, ofReal_ofNat, dirichletApprox, ofReal_sub] rw [intervalIntegral.integral_finsetSum]; swap · intro i hi apply IntervalIntegrable.mul_continuousOn ?_ (by fun_prop) rw [intervalInt ...`

B (ergodic-theory, connected_dense_or_cyclic): **NL** For \(M:\Fin k\to\Fin k\to\texttt{Bool}\), the \emph{carrier} \(\texttt{SFTCarrier}\ M = \{x : \forall i,\ M(x_i, x_{i+1})\}\) is the closed shift-invariant set of admissible sequences; as a subtype ( ) it inherits the ultrametric and, being closed in the compact full shift, is compact. The \emph{SFT shift} is the restriction of \(\sigma\), still \(2\)-Lipschitz.  
**FL** `/-- The **subshift of finite type** as a subtype of the full shift. It inherits the `PiNat` ultrametric (`Subtype.metricSpace`) and, below, compactness. -/ abbrev SFT (M : Fin k → Fin k → Bool) : Type _`

Label: ________

## 59. likely_different

A (brownian-motion, no_internal_dependencies): **NL** The elementary stochastic integrals $\bullet_B$, $\bullet_L$ and $\bullet_{\mathbb{R}}$ are linear in both arguments.  
**FL** `@[simp] lemma integral_sub_right (V : SimpleProcess E 𝓕) (X Y : ι → Ω → F) : integral B V (X - Y) = integral B V X - integral B V Y`

B (metriclearning, no_internal_dependencies): **NL** We have that $$ \scI(\fu_1) = \dot{\bigcup_{J \in \mathcal{J}'}} J\,. $$  
**FL** `/-- Part of Lemma 7.5.1. -/ lemma union_𝓙₅ (hu₁ : u₁ ∈ t) (hu₂ : u₂ ∈ t) (hu : u₁ ≠ u₂) (h2u : 𝓘 u₁ ≤ 𝓘 u₂) : ⋃ J ∈ 𝓙₅ t u₁ u₂, (J : Set X) = 𝓘 u₁ := by apply Set.Subset.antisymm · intros x hx simp only [mem_iUnion] at hx rcases hx with ⟨cube, ⟨_, interval⟩, h⟩ exact Set.mem_of_mem_of_subset h interval.left · intros x hx have existsCube : x ∈ ⋃ J ∈ 𝓙 (t.𝔖₀ u₁ u₂), (J : Set X) := 𝓘_subset_iUnion_𝓙_𝔖₀ hx simp only [mem_iUnion, exists_prop] at existsCube rcases existsCube with ⟨cube, cube_in_𝓙, ...`

Label: ________

## 60. likely_different

A (metriclearning, disconnected_with_dependencies): **NL** Let $\mathcal{B}$ be a finite collection of balls in $X$. If for some $\lambda>0$ and some measurable function $u:X\to [0,\infty)$ we have \int_{B} u(x)\, d\mu(x)\ge \lambda \mu(B) for each $B\in \mathcal{B}$, then \lambda \mu(\bigcup \mathcal{B}) \le 2^{2a}\int_X u(x)\, d\mu(x)\, . For every measurable function $v$ and $1\le p_1<p_2$ we have \|M_{\mathcal{B},p_1} v\|_{p_2}\le 2^{2a}\frac{p_2}{p_2-p_1} \|v\|_{p_2}\, . Moreover, given any measurable bounded function $w: X \to \C$ there exists ...  
**FL** `public theorem measure_biUnion_le_lintegral [OpensMeasurableSpace X] [SeparableSpace X] (𝓑 : Set ι) (l : ℝ≥0∞) (u : X → ℝ≥0∞) (h2u : ∀ i ∈ 𝓑, l * μ (ball (c i) (r i)) ≤ ∫⁻ x in ball (c i) (r i), u x ∂μ) : l * μ (⋃ i ∈ 𝓑, ball (c i) (r i)) ≤ A ^ 2 * ∫⁻ x, u x ∂μ := by have : μ (⋃ i ∈ 𝓑, ball (c i) (r i)) = ⨆ k, μ (⋃ i ∈ tr 𝓑 r k, ball (c i) (r i)) := by conv_lhs => rw [tr_union 𝓑 r, biUnion_iUnion] have : Monotone (⋃ x ∈ tr 𝓑 r ·, ball (c x) (r x)) := fun i j hij ↦ biUnion_mono (tr_mono hij)  ...`

B (ergodic-theory, dependency_chain): **NL** For a compact metric base $X$ with $\operatorname{diam} X\le 1$ and a homeomorphism $T$, the $\operatorname{embDist}$ metric induces exactly the quotient topology ( , via $\texttt{MetricSpace.ofDistTopology}$), under which the suspension space is compact, complete and separable --- hence \emph{Polish}.  
**FL** `include hτ1 in /-- **The Bowen–Walters metric space.** `embDist` packaged as a genuine `MetricSpace` instance on the constant-roof suspension space, built with `MetricSpace.ofDistTopology` against the pre-existing canonical quotient topology, so the metric topology is definitionally the quotient topology and inherited structure (`CompactSpace`, `BorelSpace`, …) carries over with no diamond. Hypotheses (`diam X ≤ 1`, continuity of `T`/`T⁻¹`, `CompactSpace X`) live on the `def`, mirroring `biS ...`

Label: ________
