/-
  LeanKg.Frontend.MacroFallbacks — Builtin macro fallbacks for notations that
  fail to elaborate when their olean-imported entries return unsupportedSyntax.

  The notations /\, \/, =, ≠, and exists are defined in Init with @[macro]
  (olean-imported) entries. When lean-kg's processFile creates env0 via
  processHeader, these entries are loaded from oleans but fail with
  unsupportedSyntax when called via evalConstCheck.

  The @[builtin_macro] attribute registers entries directly in the global
  macroAttribute.tableRef at process startup (via builtin_initialize / addBuiltin).
  Because mkInitial reads tableRef, every environment created by importModules
  (including env0) starts with these builtins.  expandMacroImpl? iterates all
  entries for a given kind, catching unsupportedSyntax; imported entries are
  prepended (tried first), so our builtins act as fallbacks.
-/

import Lean

namespace LeanKg.MacroFallbacks

@[builtin_macro «term_/\_»]
private def andMacroFallback : Lean.Macro := fun stx => do
  unless stx.isOfKind `«term_/\_» do Lean.Macro.throwUnsupported
  unless stx.getNumArgs == 3 do Lean.Macro.throwUnsupported
  let lhs : Lean.TSyntax `term := ⟨stx.getArg 0⟩
  let rhs : Lean.TSyntax `term := ⟨stx.getArg 2⟩
  `(And $lhs $rhs)

@[builtin_macro «term_∧_»]
private def unicodeAndMacroFallback : Lean.Macro := fun stx => do
  unless stx.isOfKind `«term_∧_» do Lean.Macro.throwUnsupported
  unless stx.getNumArgs == 3 do Lean.Macro.throwUnsupported
  let lhs : Lean.TSyntax `term := ⟨stx.getArg 0⟩
  let rhs : Lean.TSyntax `term := ⟨stx.getArg 2⟩
  `(And $lhs $rhs)

@[builtin_macro «term_\/_»]
private def orMacroFallback : Lean.Macro := fun stx => do
  unless stx.isOfKind `«term_\/_» do Lean.Macro.throwUnsupported
  unless stx.getNumArgs == 3 do Lean.Macro.throwUnsupported
  let lhs : Lean.TSyntax `term := ⟨stx.getArg 0⟩
  let rhs : Lean.TSyntax `term := ⟨stx.getArg 2⟩
  `(Or $lhs $rhs)

@[builtin_macro «term_∨_»]
private def unicodeOrMacroFallback : Lean.Macro := fun stx => do
  unless stx.isOfKind `«term_∨_» do Lean.Macro.throwUnsupported
  unless stx.getNumArgs == 3 do Lean.Macro.throwUnsupported
  let lhs : Lean.TSyntax `term := ⟨stx.getArg 0⟩
  let rhs : Lean.TSyntax `term := ⟨stx.getArg 2⟩
  `(Or $lhs $rhs)

@[builtin_macro «term_=_»]
private def eqMacroFallback : Lean.Macro := fun stx => do
  unless stx.isOfKind `«term_=_» do Lean.Macro.throwUnsupported
  unless stx.getNumArgs == 3 do Lean.Macro.throwUnsupported
  let lhs : Lean.TSyntax `term := ⟨stx.getArg 0⟩
  let rhs : Lean.TSyntax `term := ⟨stx.getArg 2⟩
  `(Eq $lhs $rhs)

@[builtin_macro «term_≠_»]
private def neMacroFallback : Lean.Macro := fun stx => do
  unless stx.isOfKind `«term_≠_» do Lean.Macro.throwUnsupported
  unless stx.getNumArgs == 3 do Lean.Macro.throwUnsupported
  let lhs : Lean.TSyntax `term := ⟨stx.getArg 0⟩
  let rhs : Lean.TSyntax `term := ⟨stx.getArg 2⟩
  `(Ne $lhs $rhs)

-- exists / ∃ : handles unbracketedExplicitBinders with no type annotation.
-- Replicates expandExplicitBinders ``Exists for the common case in older
-- Lean proof files. ppSpace is `skip` so idents[i][0] gives the binderIdent.
@[builtin_macro «term¬_»]
private def notMacroFallback : Lean.Macro := fun stx => do
  unless stx.isOfKind `«term¬_» do Lean.Macro.throwUnsupported
  unless stx.getNumArgs == 2 do Lean.Macro.throwUnsupported
  let p : Lean.TSyntax `term := ⟨stx.getArg 1⟩
  `(Not $p)

@[builtin_macro «termExists_,_»]
private def existsMacroFallback : Lean.Macro := fun stx => do
  unless stx.isOfKind `«termExists_,_» do Lean.Macro.throwUnsupported
  -- args: "exists" atom, xs:explicitBinders, ", " atom, body:term
  unless stx.getNumArgs == 4 do Lean.Macro.throwUnsupported
  let xs := stx.getArg 1
  let b : Lean.TSyntax `term := ⟨stx.getArg 3⟩
  let xs0 := xs.getArg 0
  unless xs0.getKind == `Lean.unbracketedExplicitBinders do Lean.Macro.throwUnsupported
  unless xs0.getArg 1 |>.isNone do Lean.Macro.throwUnsupported  -- no type annotation
  -- idents = (ppSpace binderIdent)+ array; ppSpace is skip so idents[i][0] = binderIdent
  let idents := xs0.getArg 0 |>.getArgs
  unless idents.size >= 1 do Lean.Macro.throwUnsupported
  -- Build nested Exists from right (innermost) to left (outermost)
  let mut acc : Lean.TSyntax `term := b
  for j in List.range idents.size |>.reverse do
    let identNode := idents[j]!.getArg 0
    if identNode.isIdent then
      let x : Lean.TSyntax `ident := ⟨identNode⟩
      acc ← `(Exists fun $x => $acc)
    else
      acc ← `(Exists fun _ => $acc)
  return acc

@[builtin_macro «term∃_,_»]
private def unicodeExistsMacroFallback : Lean.Macro := fun stx => do
  unless stx.isOfKind `«term∃_,_» do Lean.Macro.throwUnsupported
  -- args: "∃" atom, xs:explicitBinders, ", " atom, body:term
  unless stx.getNumArgs == 4 do Lean.Macro.throwUnsupported
  let xs := stx.getArg 1
  let b : Lean.TSyntax `term := ⟨stx.getArg 3⟩
  let xs0 := xs.getArg 0
  unless xs0.getKind == `Lean.unbracketedExplicitBinders do Lean.Macro.throwUnsupported
  unless xs0.getArg 1 |>.isNone do Lean.Macro.throwUnsupported
  let idents := xs0.getArg 0 |>.getArgs
  unless idents.size >= 1 do Lean.Macro.throwUnsupported
  let mut acc : Lean.TSyntax `term := b
  for j in List.range idents.size |>.reverse do
    let identNode := idents[j]!.getArg 0
    if identNode.isIdent then
      let x : Lean.TSyntax `ident := ⟨identNode⟩
      acc ← `(Exists fun $x => $acc)
    else
      acc ← `(Exists fun _ => $acc)
  return acc

@[builtin_macro «term[_]»]
private def listMacroFallback : Lean.Macro := fun stx => do
  unless stx.isOfKind `«term[_]» do Lean.Macro.throwUnsupported
  unless stx.getNumArgs == 3 do Lean.Macro.throwUnsupported
  let elems := stx.getArg 1 |>.getSepArgs
  let mut acc : Lean.TSyntax `term ← `(List.nil)
  for j in List.range elems.size |>.reverse do
    let elem : Lean.TSyntax `term := ⟨elems[j]!⟩
    acc ← `(List.cons $elem $acc)
  return acc

-- NOTE: <;> (Lean.Parser.Tactic.«tactic_<;>_») and other tactic macros defined via
-- `macro` in Init cannot use @[builtin_macro] here because checkSyntaxNodeKind fails:
-- tactic macro kinds from `macro` (not `syntax`) are absent from parserExtension.kinds.
-- Fix: use builtin_initialize + Lean.Elab.macroAttribute.addBuiltin in TacticFallbacks.lean.

end LeanKg.MacroFallbacks
