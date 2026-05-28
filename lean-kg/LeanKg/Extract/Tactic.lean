/-
  LeanKg.Extract.Tactic - Extract TacticRecord from TacticInfo.

  Lean v4.29.0:
  - `TacticInfo.goalsBefore : List MVarId` (already a List, no .toList needed)
  - `TacticInfo.elaborator : Name`
  - `String.leftpad` does not exist - use custom helper
-/

import LeanKg.Schema.Types
import LeanKg.Frontend.Source
import LeanKg.Extract.Goal
import LeanKg.Extract.Syntax
import Lean
import Lean.Elab.InfoTree

namespace LeanKg

open Lean Elab

-- ---------------------------------------------------------------------------
-- Padding helper (String.leftpad not available in v4.29.0 core)
-- ---------------------------------------------------------------------------

private def padLeft (width : Nat) (c : Char) (s : String) : String :=
  let pad := width - s.length
  String.ofList (List.replicate pad c) ++ s

-- ---------------------------------------------------------------------------
-- Tactic classification heuristics
-- ---------------------------------------------------------------------------

private def wrapperKinds : List String := [
  "Lean.Parser.Tactic.tacticSeq",
  "Lean.Parser.Tactic.tacticSeq1Indented",
  "Lean.Parser.Tactic.paren",
  "Lean.Parser.Term.byTactic",   -- the full `by ... end` term
  "by",                           -- the bare `by` keyword node
  "null",
  "«;»"
]

private def generatedSubtreeKinds : List String := [
  "Lean.Parser.Tactic.tacticRefine_lift_",
  "Lean.Parser.Tactic.focus",
  "focus",
  "Lean.Parser.Tactic.rotateRight",
  "Lean.cdot",
  "Lean.cdotTk",
  "Lean.Parser.Tactic.withAnnotateState",
  "Lean.Parser.Tactic.withReducible",
  "Lean.Parser.Tactic.first",
  "Lean.Parser.Tactic.applyRfl",
  "Lean.Parser.Tactic.rewriteSeq",
  "ident",
  "«[»",
  "«]»"
]

structure TacticClass where
  isUserFacing : Bool
  isWrapper    : Bool

def classifyTactic (stx : Syntax) : TacticClass :=
  let kind := stx.getKind.toString
  let isWrapper := wrapperKinds.any (· == kind) || generatedSubtreeKinds.any (· == kind)
  { isUserFacing := !isWrapper, isWrapper }

def shouldSkipGeneratedSubtree (stx : Syntax) : Bool :=
  generatedSubtreeKinds.any (· == stx.getKind.toString)

-- ---------------------------------------------------------------------------
-- Id generation
-- ---------------------------------------------------------------------------

abbrev TacticId := String

def makeTacticId (commandIdx : Nat) (tacticIdx : Nat) : TacticId :=
  let ci := padLeft 6 '0' (toString commandIdx)
  let ti := padLeft 6 '0' (toString tacticIdx)
  s!"tac-{ci}-{ti}"

private def profileEnabled : IO Bool := do
  pure ((← IO.getEnv "LEAN_KG_PROFILE").isSome)

private def profileLog (enabled : Bool) (msg : String) : IO Unit := do
  if enabled then
    let ms ← IO.monoMsNow
    IO.eprintln s!"[lean-kg profile {ms}ms] {msg}"

-- ---------------------------------------------------------------------------
-- Extract a single tactic record
-- ---------------------------------------------------------------------------

def extractTacticInfo
    (srcCtx     : SourceContext)
    (cmdId      : String)
    (commandIdx : Nat)
    (tacticIdx  : Nat)
    (depth      : Nat)
    (parentId?  : Option String)
    (declName?  : Option String)
    (ctxInfo    : ContextInfo)
    (tinfo      : TacticInfo)
    (includeExprs : Bool := false)
    (keepBeforeGoalState : Bool)
    : IO TacticRecord := do
  let stx := tinfo.stx
  let cls := classifyTactic stx
  let id  := makeTacticId commandIdx tacticIdx
  let doProfile ← profileEnabled
  profileLog doProfile s!"{id}: tactic start kind={stx.getKind} elaborator={tinfo.elaborator} before={tinfo.goalsBefore.length} after={tinfo.goalsAfter.length}"

  --let slice    := sourceSliceOf srcCtx stx
  --let reprint? := reprints stx
  let sRec     := toSyntaxRecord srcCtx.fileMap stx
  let range?   := rangeOfSyntax srcCtx.fileMap stx

  profileLog doProfile s!"{id}: goalsBefore start"
  let goalsBefore ← extractGoals ctxInfo tinfo.mctxBefore tinfo.goalsBefore includeExprs
  profileLog doProfile s!"{id}: goalsBefore done"
  profileLog doProfile s!"{id}: goalsAfter start"
  let goalsAfter  ← extractGoals ctxInfo tinfo.mctxAfter  tinfo.goalsAfter includeExprs
  profileLog doProfile s!"{id}: goalsAfter done"

  pure {
    id               := id
    commandId        := cmdId
    declarationName? := declName?
    parentId?        := parentId?
    prevSiblingId?   := none
    nextSiblingId?   := none
    childIds         := #[]   -- filled in by InfoTree walker
    depth            := depth
    siblingIndex     := 0
    siblingCount     := 1
    indexInCommand   := tacticIdx
    role             := "tactic"
    branchLabel?     := none
    range?           := range?
    --source           := slice.text
    --sourceOrigin     := slice.origin
    --reprint?         := reprint?
    syntaxRec        := sRec
    syntaxKind       := stx.getKind.toString
    elaborator       := tinfo.elaborator.toString
    elaborationMatched := true
    isUserFacing     := cls.isUserFacing
    isWrapper        := cls.isWrapper
    goalFlag         := keepBeforeGoalState
    goalsBefore      := if keepBeforeGoalState then goalsBefore else Array.empty
    goalsAfter       := goalsAfter
  }

end LeanKg
