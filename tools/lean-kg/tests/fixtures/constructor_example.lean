-- Uses And directly (no notation) so works with Init-only environment
theorem ctor_test (P Q : Prop) (h : And P Q) : And Q P := by
  constructor
  · exact h.right
  · exact h.left
