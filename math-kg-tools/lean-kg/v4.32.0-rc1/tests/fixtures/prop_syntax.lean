def test_and : True ∧ True := ⟨trivial, trivial⟩
def test_or : True ∨ False := Or.inl trivial
theorem test_eq : (1 : Nat) = 1 := rfl
