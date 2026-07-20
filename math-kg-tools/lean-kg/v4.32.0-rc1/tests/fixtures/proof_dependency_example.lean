-- Proof depends on a global lemma via `apply`/`exact`, which never showed up
-- in `dependency_refs` (signature-only). `proof_dependency_refs` should
-- resolve `Nat.zero_le` with its defining module.
theorem apply_example (n : Nat) : 0 ≤ n := by
  apply Nat.zero_le

theorem exact_example (n : Nat) : 0 ≤ n := Nat.zero_le n
