/-
  LeanKg.Extract.Command - Assemble CommandRecord from a CommandSnapshot.
-/

import LeanKg.Schema.Types
import LeanKg.Frontend.Source
import LeanKg.Frontend.Driver
import LeanKg.Extract.Declaration
import LeanKg.Extract.Message
import LeanKg.Extract.InfoTree
import Lean

namespace LeanKg

open Lean

-- ---------------------------------------------------------------------------
-- Id generation (mirrors Tactic.padLeft but local to avoid circular imports)
-- ---------------------------------------------------------------------------

private def padLeft (width : Nat) (c : Char) (s : String) : String :=
  let pad := width - s.length
  String.ofList (List.replicate pad c) ++ s

def makeCommandId (idx : Nat) : String :=
  s!"cmd-{padLeft 6 '0' (toString idx)}"

def makeDeclId (idx : Nat) : String :=
  s!"decl-{padLeft 6 '0' (toString idx)}"

-- ---------------------------------------------------------------------------
-- Command kind from Syntax
-- ---------------------------------------------------------------------------

def commandKindStr (stx : Syntax) : String :=
  stx.getKind.toString

private def profileEnabled : IO Bool := do
  pure ((← IO.getEnv "LEAN_KG_PROFILE").isSome)

private def profileLog (enabled : Bool) (msg : String) : IO Unit := do
  if enabled then
    let ms ← IO.monoMsNow
    IO.eprintln s!"[lean-kg profile {ms}ms] {msg}"

-- ---------------------------------------------------------------------------
-- Extract a CommandRecord from a snapshot
-- ---------------------------------------------------------------------------

def extractCommand
    (srcCtx        : SourceContext)
    (snap          : CommandSnapshot)
    (declCounter   : Nat)
    (includeValues : Bool)
    (includeInternalExprs : Bool := false)
    : IO (CommandRecord × Nat) := do
  let cmdId := makeCommandId snap.index
  let doProfile ← profileEnabled

  -- Messages are independent of declaration/tactic extraction. Capture them
  -- before walking info trees, which can run substantial MetaM code.
  profileLog doProfile s!"{cmdId}: messages start"
  let messages ← snap.messages.mapM (messageToRecord srcCtx.fileMap)
  profileLog doProfile s!"{cmdId}: messages done"

  -- Env diff → declaration records
  profileLog doProfile s!"{cmdId}: env diff start"
  let newNames := envDiff snap.envBefore snap.envAfter
  profileLog doProfile s!"{cmdId}: env diff done: newNames={newNames.size}"
  let mut decls : Array DeclarationRecord := #[]
  let mut dc := declCounter
  for name in newNames do
    profileLog doProfile s!"{cmdId}: decl {name} start"
    match snap.envAfter.find? name with
    | none => pure ()
    | some ci =>
      let did := makeDeclId dc
      dc := dc + 1
      let (statementSource?, proofSource?) : Option String × Option String :=
        match snap.range?, valueOf? ci, findDeclValNode? snap.stx with
        | some cmdRange, some _, some valNode =>
          match rangeOfSyntax srcCtx.fileMap valNode with
          | some valRange =>
            let statementRange : SourceRange := { start := cmdRange.start, stop := valRange.start }
            (some (sliceSource srcCtx.source statementRange), some (sliceSource srcCtx.source valRange))
          | none => (some snap.source, none)
        | _, _, _ => (some snap.source, none)
      let decl ← extractDeclaration cmdId did name ci snap.envAfter includeValues includeInternalExprs
        snap.range? (some snap.source) statementSource? proofSource?
      decls := decls.push decl
    profileLog doProfile s!"{cmdId}: decl {name} done"

  -- Primary declaration name for tactic attachment
  let primaryDeclName? := decls.find? (fun d => !d.isGenerated) |>.map (·.name)

  -- Public tactic/proof tree from source syntax, annotated with InfoTree goals.
  profileLog doProfile s!"{cmdId}: tactics start"
  let (tactics, initialId) ← extractTacticsFromSyntax srcCtx cmdId snap.index primaryDeclName? snap.stx snap.infoTrees includeInternalExprs
  profileLog doProfile s!"{cmdId}: tactics done: extracted={tactics.size}"

  -- NOTE: source/sourceOrigin/reprint are not strictly necessary to include since we can recover that
  --       information from the source itself using the range that is provided.  There may be cases where
  --       the range is bogus and we might want it, but for now disable including the raw text.
  let cmd : CommandRecord := {
    id           := cmdId
    index        := snap.index
    kind         := commandKindStr snap.stx
    range?       := snap.range?
    --source       := snap.source
    --sourceOrigin := snap.sourceOrigin
    --reprint?     := reprints snap.stx
    namespace?   := none
    declarations := decls
    tactics      := tactics
    messages     := messages
    initialGoalTactic? := initialId
  }
  pure (cmd, dc)

end LeanKg
