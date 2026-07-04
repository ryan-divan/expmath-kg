theorem mp_example (P Q : Prop) : P → (P → Q) → Q := by
  intro hP
  intro hPQ
  exact hPQ hP
