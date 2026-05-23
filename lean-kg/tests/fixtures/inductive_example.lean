inductive MyNat where
  | zero : MyNat
  | succ (n : MyNat) : MyNat

inductive MyList (α : Type) where
  | nil : MyList α
  | cons (head : α) (tail : MyList α) : MyList α
