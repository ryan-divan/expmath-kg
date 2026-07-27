# Representative multi-FL cases

## no_internal_dependencies — metriclearning::2ab2757dc1d7:E07002

NL (lemma): For each $\mathfrak{S} \subset \fP$, we have \bigcup_{I \in \mathcal{D}} I = \dot{\bigcup_{J \in \mathcal{J}(\mathfrak{S})}} J and \bigcup_{I \in \mathcal{D}} I = \dot{\bigcup_{L \in \mathcal{L}(\mathfrak{S})}} L\,.

### TileStructure.Forest.pairwiseDisjoint_𝓙

- Lean: `lemma pairwiseDisjoint_𝓙 : (𝓙 𝔖).PairwiseDisjoint (fun I ↦ (I : Set X)) := fun I mI J mJ hn ↦ by have : IsAntichain (· ≤ ·) (𝓙 𝔖) := setOf_maximal_antichain _ exact (le_or_ge_or_disjoint.resolve_left (this mI mJ hn)).resolve_left (this mJ mI hn.symm)`
- Internal dependency degree: in=0, out=0
- Rules overlap (NL→FL, FL→NL, sum): 0.368, 0.167, 0.535
- LLM overlap (NL→FL, FL→NL, sum): 0.196, 0.375, 0.571

### TileStructure.Forest.biUnion_𝓙

- Lean: `/-- Part of Lemma 7.1.2 -/ @[simp] lemma biUnion_𝓙 : ⋃ J ∈ 𝓙 𝔖, J = ⋃ I : Grid X, (I : Set X) := by classical refine subset_antisymm (iUnion₂_subset_iUnion ..) fun x mx ↦ ?_ simp_rw [mem_iUnion] at mx ⊢; obtain ⟨I, mI⟩ := mx obtain ⟨J, sJ, mJ⟩ := Grid.exists_containing_subcube _ ⟨le_rfl, scale_mem_Icc.1⟩ mI have : J ∈ (𝓙₀ 𝔖).toFinset := by rw [mem_toFinset]; left; exact sJ obtain ⟨M, lM, maxM⟩ := (𝓙₀ 𝔖).toFinset.exists_le_maximal this simp_rw [mem_toFinset] at maxM use M, maxM, (Grid.le_def.mp lM).1 mJ`
- Internal dependency degree: in=0, out=0
- Rules overlap (NL→FL, FL→NL, sum): 0.474, 0.200, 0.674
- LLM overlap (NL→FL, FL→NL, sum): 0.174, 0.333, 0.507

### TileStructure.Forest.biUnion_𝓛

- Lean: `/-- Part of Lemma 7.1.2 -/ @[simp] lemma biUnion_𝓛 : ⋃ J ∈ 𝓛 𝔖, J = ⋃ I : Grid X, (I : Set X) := by classical refine subset_antisymm (iUnion₂_subset_iUnion ..) fun x mx ↦ ?_ simp_rw [mem_iUnion] at mx ⊢; obtain ⟨I, mI⟩ := mx obtain ⟨J, sJ, mJ⟩ := Grid.exists_containing_subcube _ ⟨le_rfl, scale_mem_Icc.1⟩ mI have : J ∈ (𝓛₀ 𝔖).toFinset := by rw [mem_toFinset]; left; exact sJ obtain ⟨M, lM, maxM⟩ := (𝓛₀ 𝔖).toFinset.exists_le_maximal this simp_rw [mem_toFinset] at maxM use M, maxM, (Grid.le_def.mp lM).1 mJ`
- Internal dependency degree: in=0, out=0
- Rules overlap (NL→FL, FL→NL, sum): 0.526, 0.217, 0.744
- LLM overlap (NL→FL, FL→NL, sum): 0.196, 0.375, 0.571

### TileStructure.Forest.pairwiseDisjoint_𝓛

- Lean: `/-- Part of Lemma 7.1.2 -/ lemma pairwiseDisjoint_𝓛 : (𝓛 𝔖).PairwiseDisjoint (fun I ↦ (I : Set X)) := fun I mI J mJ hn ↦ by have : IsAntichain (· ≤ ·) (𝓛 𝔖) := setOf_maximal_antichain _ exact (le_or_ge_or_disjoint.resolve_left (this mI mJ hn)).resolve_left (this mJ mI hn.symm)`
- Internal dependency degree: in=0, out=0
- Rules overlap (NL→FL, FL→NL, sum): 0.368, 0.167, 0.535
- LLM overlap (NL→FL, FL→NL, sum): 0.348, 0.500, 0.848

## dependency_chain — metriclearning::2ab2757dc1d7:E05916

NL (lemma): Let $-S\le s_1\le s_2\le S$ and let $x_1,x_2\in X$. Define \varphi(y) := \overline{K_{s_1}(x_1, y)} K_{s_2}(x_2, y) \, . If $\varphi(y)\neq 0$, then y\in B(x_1, D^{s_1})\, . Moreover, we have with $\tau = 1/a$ \|\varphi\|_{C^\tau(B(x_1, 2 D^{s_1}))}\le \frac{2^{231 a^3}}{\mu(B(x_1, D^{s_1}))\mu(B(x_2, D^{s_2}))} \, .

### Tile.mem_ball_of_correlation_ne_zero

- Lean: `/-- First part of Lemma 6.2.1 (eq. 6.2.2). -/ lemma mem_ball_of_correlation_ne_zero {s₁ s₂ : ℤ} {x₁ x₂ y : X} (hy : correlation s₁ s₂ x₁ x₂ y ≠ 0) : y ∈ ball x₁ (D ^ s₁) := by have hKs : Ks s₁ x₁ y ≠ 0 := by simp only [correlation, ne_eq, mul_eq_zero, map_eq_zero, not_or] at hy exact hy.1 rw [mem_ball, dist_comm] exact (dist_mem_Icc_of_Ks_ne_zero hKs).2.trans_lt (half_lt_self_iff.mpr (defaultD_pow_pos a s₁))`
- Internal dependency degree: in=0, out=1
- Rules overlap (NL→FL, FL→NL, sum): 0.300, 0.364, 0.664
- LLM overlap (NL→FL, FL→NL, sum): 0.173, 0.412, 0.585

### Tile.correlation_kernel_bound

- Lean: `/-- Second part of Lemma 6.2.1 (eq. 6.2.3). -/ lemma correlation_kernel_bound {s₁ s₂ : ℤ} {x₁ x₂ : X} (hs : s₁ ≤ s₂) : iHolENorm (correlation s₁ s₂ x₁ x₂) x₁ (2 * D ^ s₁) τ ≤ C6_2_1 a / (volume (ball x₁ (D ^ s₁)) * volume (ball x₂ (D ^ s₂))) := by -- 6.2.4 have hφ' (y : X) : ‖correlation s₁ s₂ x₁ x₂ y‖ₑ ≤ (C2_1_3 a) ^ 2 / (volume (ball x₁ (D ^ s₁)) * volume (ball x₂ (D ^ s₂))):= by simp only [correlation, enorm_mul, RCLike.enorm_conj, pow_two, ENNReal.mul_div_mul_comm (.inr measure_ball_ne_top) (.inl measure_ball_ne_top)] exact mul_le_mul' enorm_Ks_le enorm_Ks_le -- Bound 6.2.6 + 6.2.7 calc _ ≤ C2_1_3 a ^ 2 / (volume (ball x₁ (D ^ s₁)) * volume (ball x₂ (D ^ s₂))) + 2 ^ ((2 * 𝕔 + 5 + 𝕔 / 4) * a ^ 3) / (volume (ball x₁ (D ^ s₁)) * volume (ball x₂ (D ^ s₂))) := by apply add_le_add (iSup₂_le fun x _ ↦ hφ' x) simp only [ENNReal.mul_iSup, iSup_le_iff] intro z hz z' hz' hzz' convert e625 hzz' hs rw [ENNReal.ofReal_mul zero_le_two, ENNReal.ofReal_ofNat, ← Real.rpow_intCast, ← ENNReal.ofReal_rpow_of_pos (realD_pos _), ENNReal.ofReal_natCast, ENNReal.rpow_intCast] _ ≤ _ := by rw [← ENNReal.add_div] refine ENNReal.div_le_div_right ?_ _ rw [C2_1_3, C6_2_1] norm_cast rw [← pow_mul] apply add_l ...`
- Internal dependency degree: in=0, out=1
- Rules overlap (NL→FL, FL→NL, sum): 0.375, 0.319, 0.694
- LLM overlap (NL→FL, FL→NL, sum): 0.272, 0.379, 0.651

### Tile.correlation

- Lean: `/-- Def 6.2.1 (from Lemma 6.2.1), denoted by `φ(y)` in the blueprint. -/ def correlation (s₁ s₂ : ℤ) (x₁ x₂ y : X) : ℂ := conj (Ks s₁ x₁ y) * Ks s₂ x₂ y`
- Internal dependency degree: in=2, out=0
- Rules overlap (NL→FL, FL→NL, sum): 0.075, 0.150, 0.225
- LLM overlap (NL→FL, FL→NL, sum): 0.198, 0.471, 0.668

## disconnected_with_dependencies — metriclearning::2ab2757dc1d7:E08296

NL (lemma): There exists a family of functions $\chi_J$, $J \in \mathcal{J}'$ such that \mathbf{1}_{\scI(\fu_1)} = \sum_{J \in \mathcal{J}'} \chi_J\,, and for all $J \in \mathcal{J}'$ and all $y,y' \in \scI(\fu_1)$ 0 \leq \chi_J(y) \leq \mathbf{1}_{B(J)}(y)\,, |\chi_J(y) - \chi_J(y')| \le 2^{227a^3} \frac{\rho(y,y')}{D^{s(J)}}\,.

### TileStructure.Forest.dist_χ_le

- Lean: `/-- Part of Lemma 7.5.2. -/ lemma dist_χ_le (hu₁ : u₁ ∈ t) (hu₂ : u₂ ∈ t) (hu : u₁ ≠ u₂) (h2u : 𝓘 u₁ ≤ 𝓘 u₂) (hJ : J ∈ 𝓙₅ t u₁ u₂) (mx : x ∈ 𝓘 u₁) (mx' : x' ∈ 𝓘 u₁) : dist (χ t u₁ u₂ J x) (χ t u₁ u₂ J x') ≤ C7_5_2 a * dist x x' / D ^ s J := by classical by_cases hxx : x ∉ ball (c J) (8 * D ^ s J) ∧ x' ∉ ball (c J) (8 * D ^ s J) · have n₁ := χ_le_indicator hJ (x := x) rw [indicator_of_notMem hxx.1, nonpos_iff_eq_zero] at n₁ have n₂ := χ_le_indicator hJ (x := x') rw [indicator_of_notMem hxx.2, nonpos_iff_eq_zero] at n₂ rw [n₁, n₂, dist_self]; positivity rw [not_and_or, not_notMem, not_notMem] at hxx wlog hx : x ∈ ball (c J) (8 * D ^ s J) generalizing x x' · rw [or_comm] at hxx; specialize this mx' mx hxx (hxx.resolve_right hx) rwa [dist_comm, dist_comm x' x] at this clear hxx let ctx := χtilde J u₁ x let ctx' := χtilde J u₁ x' let ax := ∑ J' ∈ 𝓙₅ t u₁ u₂, χtilde J' u₁ x let ax' := ∑ J' ∈ 𝓙₅ t u₁ u₂, χtilde J' u₁ x' have ax4 : 4 ≤ ax := (four_lt_sum_χtilde hu₁ hu₂ hu h2u mx).le have ax'4 : 4 ≤ ax' := (four_lt_sum_χtilde hu₁ hu₂ hu h2u mx').le have nax : (ax : ℝ) ≠ 0 := by exact_mod_cast (zero_lt_four.trans_le ax4).ne' have nax' : (ax' : ℝ) ≠ 0 := by exact_mod_cast (zero_lt_four.trans_ ...`
- Internal dependency degree: in=0, out=1
- Rules overlap (NL→FL, FL→NL, sum): 0.273, 0.158, 0.431
- LLM overlap (NL→FL, FL→NL, sum): 0.293, 0.393, 0.686

### TileStructure.Forest.sum_χ

- Lean: `open scoped Classical in /-- Part of Lemma 7.5.2. -/ lemma sum_χ (hu₁ : u₁ ∈ t) (hu₂ : u₂ ∈ t) (hu : u₁ ≠ u₂) (h2u : 𝓘 u₁ ≤ 𝓘 u₂) (x : X) : ∑ J ∈ 𝓙₅ t u₁ u₂, χ t u₁ u₂ J x = (𝓘 u₁ : Set X).indicator 1 x := by simp_rw [χ, ← Finset.sum_div, NNReal.div_self_eq_ite, indicator, Pi.one_apply] refine if_congr ?_ rfl rfl simp_rw [Finset.sum_pos_iff, mem_toFinset, χtilde_pos_iff] conv_lhs => enter [1, J]; rw [and_rotate] rw [exists_and_left, Grid.mem_def, and_iff_left_iff_imp, ← union_𝓙₅ hu₁ hu₂ hu h2u]; intro mx rw [mem_iUnion₂] at mx; obtain ⟨J, mJ, hJ⟩ := mx refine ⟨J, Grid_subset_ball.trans (ball_subset_ball ?_) hJ, mJ⟩ change (4 : ℝ) * D ^ s J ≤ _; gcongr; norm_num`
- Internal dependency degree: in=0, out=0
- Rules overlap (NL→FL, FL→NL, sum): 0.273, 0.170, 0.443
- LLM overlap (NL→FL, FL→NL, sum): 0.207, 0.327, 0.534

### TileStructure.Forest.χ_le_indicator

- Lean: `/-- Part of Lemma 7.5.2. -/ lemma χ_le_indicator (hJ : J ∈ 𝓙₅ t u₁ u₂) : χ t u₁ u₂ J x ≤ (ball (c J) (8 * D ^ s J)).indicator 1 x := by classical simp_rw [χ, indicator, Pi.one_apply] split_ifs with h · apply NNReal.div_le_of_le_mul; rw [one_mul] apply Finset.single_le_sum (f := fun J ↦ χtilde J u₁ x) (fun _ _ ↦ zero_le) rwa [mem_toFinset] · have : χtilde J u₁ x = 0 := by contrapose! h; rw [← zero_lt_iff, χtilde_pos_iff] at h; exact h.2 simp [this]`
- Internal dependency degree: in=1, out=0
- Rules overlap (NL→FL, FL→NL, sum): 0.242, 0.154, 0.396
- LLM overlap (NL→FL, FL→NL, sum): 0.354, 0.569, 0.922

## connected_dense_or_cyclic — ergodic-theory::9c9561c53c38:E00356

NL (definition): For \(M:\Fin k\to\Fin k\to\texttt{Bool}\), the \emph{carrier} \(\texttt{SFTCarrier}\ M = \{x : \forall i,\ M(x_i, x_{i+1})\}\) is the closed shift-invariant set of admissible sequences; as a subtype ( ) it inherits the ultrametric and, being closed in the compact full shift, is compact. The \emph{SFT shift} is the restriction of \(\sigma\), still \(2\)-Lipschitz.

### ErgodicTheory.sftShiftMap

- Lean: `/-- The **left shift on the SFT**: the restriction of the full shift `shiftMap`. Admissibility is preserved because dropping the first symbol shifts every transition index down by one. -/ def sftShiftMap (M : Fin k → Fin k → Bool) : SFT M → SFT M`
- Internal dependency degree: in=0, out=2
- Rules overlap (NL→FL, FL→NL, sum): 0.111, 0.556, 0.667
- LLM overlap (NL→FL, FL→NL, sum): 0.110, 0.200, 0.310

### ErgodicTheory.SFT

- Lean: `/-- The **subshift of finite type** as a subtype of the full shift. It inherits the `PiNat` ultrametric (`Subtype.metricSpace`) and, below, compactness. -/ abbrev SFT (M : Fin k → Fin k → Bool) : Type _`
- Internal dependency degree: in=1, out=1
- Rules overlap (NL→FL, FL→NL, sum): 0.067, 0.333, 0.400
- LLM overlap (NL→FL, FL→NL, sum): 0.110, 0.474, 0.583

### ErgodicTheory.SFTCarrier

- Lean: `/-- The **carrier of the subshift of finite type** cut out of the full shift `Shift (Fin k)` by the transition matrix `M`: the set of sequences whose consecutive symbols are `M`-admissible. -/ def SFTCarrier (M : Fin k → Fin k → Bool) : Set (Shift (Fin k))`
- Internal dependency degree: in=2, out=0
- Rules overlap (NL→FL, FL→NL, sum): 0.111, 0.556, 0.667
- LLM overlap (NL→FL, FL→NL, sum): 0.110, 0.300, 0.410
