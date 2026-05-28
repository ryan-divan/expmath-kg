/-
  LeanKg.Frontend.TacticFallbacks - builtin macro fallbacks for tactic macros
  whose imported olean entries are unavailable when lean-kg builds frontend
  environments with processHeader/importModules.

  These use KeyedDeclsAttribute.addBuiltin directly instead of @[builtin_macro],
  because some tactic macro node kinds are created by `macro`, not `syntax`, and
  are therefore rejected by checkSyntaxNodeKind at compile time.
-/

import Lean
import Init.Tactics

namespace LeanKg.TacticFallbacks

open Lean
open Parser.Tactic

private def seqTacticFallback : Lean.Macro := fun stx => do
  unless stx.isOfKind `Lean.Parser.Tactic.«tactic_<;>_» do
    Lean.Macro.throwUnsupported
  unless stx.getNumArgs == 3 do
    Lean.Macro.throwUnsupported
  let x : Lean.TSyntax `tactic := ⟨stx.getArg 0⟩
  let tk : Syntax := stx.getArg 1
  let y : Lean.TSyntax `tactic := ⟨stx.getArg 2⟩
  `(tactic|
    focus
      $x:tactic
      with_annotate_state $tk skip
      all_goals $y:tactic)

private def rwSeqFallback : Lean.Macro := fun stx => do
  unless stx.isOfKind `Lean.Parser.Tactic.rwSeq do
    Lean.Macro.throwUnsupported
  match stx with
  | `(tactic| rw $c:optConfig $s:rwRuleSeq $[$l:location]?) =>
    match s with
    | `(rwRuleSeq| [$rs,*]%$rbrak) =>
      `(tactic|
        (rewrite $c:optConfig [$rs,*] $[$l:location]?;
         with_annotate_state $rbrak (first | with_reducible apply_rfl | with_reducible eq_refl | skip)))
    | _ => Lean.Macro.throwUnsupported
  | _ => Lean.Macro.throwUnsupported

private def haveFallback : Lean.Macro := fun stx => do
  unless stx.isOfKind `Lean.Parser.Tactic.tacticHave__ do
    Lean.Macro.throwUnsupported
  match stx with
  | `(tactic| have%$haveTk $id:letId $bs* : $type := by%$byTk $tacs*) =>
    let tac ← Lean.withRef byTk `(tactic| with_annotate_state $byTk ($tacs*))
    let tac ← `(tacticSeq| $tac:tactic)
    let tac ← Lean.withRef byTk `(tactic| case body => $(.mk tac):tacticSeq)
    Lean.withRef haveTk `(tactic| focus
      refine no_implicit_lambda% (have $id:letId $bs* : $type := ?body; ?_)
      $tac)
  | `(tactic| have $c:letConfig $d:letDecl) =>
    `(tactic| focus (refine no_implicit_lambda% (have $c:letConfig $d:letDecl; ?_); rotate_right))
  | _ => Lean.Macro.throwUnsupported

builtin_initialize
  Lean.Elab.macroAttribute.addBuiltin
    `Lean.Parser.Tactic.«tactic_<;>_» ``seqTacticFallback seqTacticFallback
  Lean.Elab.macroAttribute.addBuiltin
    `Lean.Parser.Tactic.rwSeq ``rwSeqFallback rwSeqFallback
  Lean.Elab.macroAttribute.addBuiltin
    `Lean.Parser.Tactic.tacticHave__ ``haveFallback haveFallback

end LeanKg.TacticFallbacks
