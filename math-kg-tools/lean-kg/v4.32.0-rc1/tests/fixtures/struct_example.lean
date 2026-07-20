structure Point where
  x : Nat
  y : Nat

structure Colored (α : Type) where
  value : α
  color : String
