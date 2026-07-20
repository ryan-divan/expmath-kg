/-
  LeanKg.Extract.InfoTree - Walk InfoTree and collect TacticRecords.

  Lean v4.29.0 InfoTree API:
  - `InfoTree.context (partial : PartialContextInfo) (child : InfoTree) : InfoTree`
  - `InfoTree.node (info : Info) (children : PersistentArray InfoTree) : InfoTree`
  - `InfoTree.hole (mvarId : MVarId) : InfoTree`
  - `PartialContextInfo.mergeIntoOuter? : PartialContextInfo → Option ContextInfo → Option ContextInfo`
  - `Info.updateContext? : Option ContextInfo → Info → Option ContextInfo`
  - `PersistentArray` is NOT directly iterable - use `.toArray` for `for` loops
-/

import LeanKg.Schema.Types
import LeanKg.Frontend.Source
import LeanKg.Extract.Tactic
import LeanKg.Extract.Goal
import Lean
import Lean.Elab.InfoTree

namespace LeanKg

open Lean Elab

-- ---------------------------------------------------------------------------
-- Mutable state for deterministic tactic indexing
-- ---------------------------------------------------------------------------

structure InfoTreeState where
  counter : Nat := 0
  tactics : Array TacticRecord := #[]

abbrev InfoTreeM := StateT InfoTreeState IO

private def nextIndex : InfoTreeM Nat := do
  let s ← get
  set { s with counter := s.counter + 1 }
  pure s.counter

private def addTactic (t : TacticRecord) : InfoTreeM Unit :=
  modify fun s => { s with tactics := s.tactics.push t }

-- Maximum recursion depth to prevent native stack overflow on deep info trees
-- (structure elaboration can generate very deeply nested trees)
private def maxTreeRecursionDepth : Nat := 500

-- ---------------------------------------------------------------------------
-- Syntax-first proof/tactic extraction
--
-- The public proof structure should follow the syntax the user wrote.  Lean's
-- InfoTree is still the source of goal states, but it is an elaboration trace:
-- macro expansions and generated wrapper tactics are intentionally not used as
-- the canonical tree.
-- ---------------------------------------------------------------------------

structure SourceNodeClass where
  role : String
  branchLabel? : Option String := none
  isUserFacing : Bool
  isWrapper : Bool

inductive SourceProofNode where
  | mk (stx : Syntax) (info : SourceNodeClass) (children : Array SourceProofNode)

instance : Inhabited SourceProofNode where
  default := .mk .missing { role := "tactic", isUserFacing := false, isWrapper := true } #[]

namespace SourceProofNode

def stx : SourceProofNode → Syntax
  | .mk stx _ _ => stx

def nodeInfo : SourceProofNode → SourceNodeClass
  | .mk _ cls _ => cls

def children : SourceProofNode → Array SourceProofNode
  | .mk _ _ children => children

end SourceProofNode

private def isTacticSeqKind (kind : String) : Bool :=
  kind == "Lean.Parser.Tactic.tacticSeq" ||
  kind == "Lean.Parser.Tactic.tacticSeq1Indented"

private def isBranchKind (kind : String) : Bool :=
  kind == "Lean.cdot" ||
  kind == "Lean.Parser.Tactic.case" ||
  kind.startsWith "Lean.Parser.Tactic.case"

private def isTacticArgumentKind (kind : String) : Bool :=
  kind == "Lean.Parser.Tactic.optConfig" ||
  kind == "Lean.Parser.Tactic.rwRuleSeq" ||
  kind == "Lean.Parser.Tactic.rwRule" ||
  kind == "Lean.Parser.Tactic.simpArgs" ||
  kind == "Lean.Parser.Tactic.simpaArgsRest" ||
  kind == "Lean.Parser.Tactic.simpLemma" ||
  kind == "Lean.Parser.Tactic.location" ||
  kind == "Lean.Parser.Tactic.locationHyp" ||
  kind == "Lean.Parser.Tactic.locationType" ||
  kind == "Lean.Parser.Tactic.rcasesPat.one" ||
  kind == "Lean.Parser.Tactic.rcasesPatMed" ||
  kind == "Lean.Parser.Tactic.rintroPat.one" ||
  kind == "Mathlib.Tactic.linarithArgsRest"

private def isSourceTacticKind (kind : String) : Bool :=
  !isTacticArgumentKind kind && (
  (kind.startsWith "Lean.Parser.Tactic." && !isTacticSeqKind kind) ||
  kind.startsWith "Mathlib.Tactic." ||
  kind.startsWith "Batteries.Tactic." ||
  kind.startsWith "tactic" ||
  kind == "Lean.calcTactic")

private def classifySourceNode (stx : Syntax) : Option SourceNodeClass :=
  let kind := stx.getKind.toString
  if kind == "Lean.Parser.Term.byTactic" then
    some { role := "proof", isUserFacing := false, isWrapper := true }
  else if isTacticSeqKind kind then
    some { role := "sequence", isUserFacing := false, isWrapper := true }
  else if isBranchKind kind then
    let label := if kind == "Lean.cdot" then "·" else "case"
    some { role := "branch", branchLabel? := some label, isUserFacing := false, isWrapper := true }
  else if isSourceTacticKind kind then
    some { role := "tactic", isUserFacing := true, isWrapper := false }
  else
    none

partial def collectSourceProofNodes (stx : Syntax) : Array SourceProofNode :=
  Id.run do
    let mut nodes : Array SourceProofNode := #[]
    for child in stx.getArgs do
      match classifySourceNode child with
      | some cls =>
        nodes := nodes.push (.mk child cls (collectSourceProofNodes child))
      | none =>
        nodes := nodes ++ collectSourceProofNodes child
    nodes

structure TacticInfoCandidate where
  ctxInfo : ContextInfo
  tinfo : TacticInfo
  range? : Option SourceRange
  syntaxKind : String
  elaborator : String

partial def collectTacticInfoCandidates
    (srcCtx : SourceContext)
    (ctx? : Option ContextInfo)
    (tree : InfoTree)
    : Array TacticInfoCandidate :=
  match tree with
  | .hole _ => #[]
  | .context partialCtx subtree =>
    collectTacticInfoCandidates srcCtx (partialCtx.mergeIntoOuter? ctx?) subtree
  | .node info children => Id.run do
    let ctx? := info.updateContext? ctx?
    let mut out : Array TacticInfoCandidate := #[]
    match info, ctx? with
    | .ofTacticInfo tinfo, some ctxInfo =>
      out := out.push {
        ctxInfo := ctxInfo
        tinfo := tinfo
        range? := rangeOfSyntax srcCtx.fileMap tinfo.stx
        syntaxKind := tinfo.stx.getKind.toString
        elaborator := tinfo.elaborator.toString
      }
    | _, _ => ()
    for child in children.toArray do
      out := out ++ collectTacticInfoCandidates srcCtx ctx? child
    out

def collectTacticInfoCandidatesFromTrees
    (srcCtx : SourceContext)
    (trees : Array InfoTree)
    : Array TacticInfoCandidate :=
  Id.run do
    let mut out : Array TacticInfoCandidate := #[]
    for tree in trees do
      out := out ++ collectTacticInfoCandidates srcCtx none tree
    out

private def findMatchingCandidate
    (srcCtx : SourceContext)
    (stx : Syntax)
    (cands : Array TacticInfoCandidate)
    : Option TacticInfoCandidate :=
  match rangeOfSyntax srcCtx.fileMap stx with
  | none => none
  | some r =>
    let kind := stx.getKind.toString
    match cands.find? (fun c => c.range? == some r && c.syntaxKind == kind) with
    | some c => some c
    | none => cands.find? (fun c => c.range? == some r)

private def extractCandidateGoals
    (cand : TacticInfoCandidate)
    (includeExprs : Bool)
    (needBefore : Bool)
    (cache? : Option SurfaceExprCache)
    : IO (Array GoalRecord × Array GoalRecord) := do
  let before ←
    if needBefore then
      extractGoals cand.ctxInfo cand.tinfo.mctxBefore cand.tinfo.goalsBefore includeExprs cache?
    else
      pure #[]
  let after  ← extractGoals cand.ctxInfo cand.tinfo.mctxAfter  cand.tinfo.goalsAfter includeExprs cache?
  pure (before, after)

partial def flattenSourceProofNode
    (srcCtx : SourceContext)
    (cmdId : String)
    (cmdIdx : Nat)
    (declName? : Option String)
    (cands : Array TacticInfoCandidate)
    (includeExprs : Bool)
    (cache? : Option SurfaceExprCache)
    (parentId? : Option String)
    (depth : Nat)
    (nextIdx : Nat)
    (node : SourceProofNode)
    (haveSeenInitialGoals: Bool)
    : IO (Array TacticRecord × Nat × String × Bool × Option String) := do
  let id := makeTacticId cmdIdx nextIdx
  let mut idx := nextIdx + 1
  let mut childRecords : Array TacticRecord := #[]
  let mut childIds : Array String := #[]
  let mut gotInitialGoals := haveSeenInitialGoals
  let mut sawInitialId := none
  for child in node.children do
    let (records, nextIdx', childId, sawInitialGoals, initialId) ←
      flattenSourceProofNode srcCtx cmdId cmdIdx declName? cands includeExprs cache? (some id) (depth + 1) idx child gotInitialGoals
    gotInitialGoals := sawInitialGoals
    if Option.isSome initialId then
      sawInitialId := initialId
    idx := nextIdx'
    childIds := childIds.push childId
    childRecords := childRecords ++ records

  let stx := node.stx
  let cls := node.nodeInfo
  let cand? := findMatchingCandidate srcCtx stx cands
  let (goalsBefore, goalsAfter) ←
    match cand? with
    | some cand =>
      if cls.isUserFacing then
        extractCandidateGoals cand includeExprs (!gotInitialGoals) cache?
      else
        pure (#[], #[])
    | none => pure (#[], #[])
  --let slice := sourceSliceOf srcCtx stx
  let record : TacticRecord := {
    id := id
    commandId := cmdId
    declarationName? := declName?
    parentId? := parentId?
    prevSiblingId? := none
    nextSiblingId? := none
    childIds := childIds
    depth := depth
    siblingIndex := 0
    siblingCount := 1
    indexInCommand := nextIdx
    role := cls.role
    branchLabel? := cls.branchLabel?
    range? := rangeOfSyntax srcCtx.fileMap stx
    --source := slice.text
    --sourceOrigin := slice.origin
    --reprint? := reprints stx
    syntaxRec := toSyntaxRecord srcCtx.fileMap stx
    syntaxKind := stx.getKind.toString
    elaborator := cand?.map (·.elaborator) |>.getD ""
    elaborationMatched := cand?.isSome
    isUserFacing := cls.isUserFacing
    isWrapper := cls.isWrapper
    goalsBefore? := if gotInitialGoals then none else some goalsBefore
    goalsAfter := goalsAfter
  }
  if gotInitialGoals == false && Array.size goalsBefore > 0 && Option.isNone sawInitialId then
    sawInitialId := some id
  gotInitialGoals := gotInitialGoals || (Array.size goalsBefore > 0)
  pure (#[record] ++ childRecords, idx, id, gotInitialGoals, sawInitialId)

private def withSiblingDataFor
    (siblingIds : Array String)
    (records : Array TacticRecord)
    : Array TacticRecord :=
  Id.run do
    let mut out := records
    for i in List.range siblingIds.size do
      let id := siblingIds[i]!
      let prev? := if i == 0 then none else some siblingIds[i - 1]!
      let next? := if i + 1 < siblingIds.size then some siblingIds[i + 1]! else none
      out := out.map fun r =>
        if r.id == id then
          { r with
            prevSiblingId? := prev?
            nextSiblingId? := next?
            siblingIndex := i
            siblingCount := siblingIds.size
          }
        else r
    out

private def applySiblingData (rootIds : Array String) (records : Array TacticRecord) : Array TacticRecord :=
  Id.run do
    let mut out := withSiblingDataFor rootIds records
    for r in records do
      out := withSiblingDataFor r.childIds out
    out

def extractTacticsFromSyntax
    (srcCtx : SourceContext)
    (cmdId : String)
    (cmdIdx : Nat)
    (declName? : Option String)
    (cmdStx : Syntax)
    (trees : Array InfoTree)
    (includeExprs : Bool := false)
    : IO (Array TacticRecord × Option String) := do
  let doProfile ← pure ((← IO.getEnv "LEAN_KG_PROFILE").isSome)
  let startNodes ← if doProfile then IO.monoMsNow else pure 0
  let nodes := collectSourceProofNodes cmdStx
  if doProfile then
    let stopNodes ← IO.monoMsNow
    IO.eprintln s!"[lean-kg profile {stopNodes}ms] extractTacticsFromSyntax: collectSourceProofNodes elapsed={stopNodes - startNodes}ms nodes={nodes.size}"
  let startCands ← if doProfile then IO.monoMsNow else pure 0
  let cands := collectTacticInfoCandidatesFromTrees srcCtx trees
  let surfaceCache ← mkSurfaceExprCache
  if doProfile then
    let stopCands ← IO.monoMsNow
    IO.eprintln s!"[lean-kg profile {stopCands}ms] extractTacticsFromSyntax: collectTacticInfoCandidates elapsed={stopCands - startCands}ms cands={cands.size}"
  let mut idx := 0
  let mut records : Array TacticRecord := #[]
  let mut rootIds : Array String := #[]
  let mut gotInitialGoals : Bool := false
  let mut initialId : Option String := none
  let startFlatten ← if doProfile then IO.monoMsNow else pure 0
  for node in nodes do
    let (nodeRecords, nextIdx, rootId, initialGoals, sawInitialId) ←
      flattenSourceProofNode srcCtx cmdId cmdIdx declName? cands includeExprs (some surfaceCache) none 0 idx node gotInitialGoals
    gotInitialGoals := initialGoals
    if Option.isSome sawInitialId && Option.isNone initialId then initialId := sawInitialId
    idx := nextIdx
    rootIds := rootIds.push rootId
    records := records ++ nodeRecords
  if doProfile then
    let stopFlatten ← IO.monoMsNow
    IO.eprintln s!"[lean-kg profile {stopFlatten}ms] extractTacticsFromSyntax: flatten elapsed={stopFlatten - startFlatten}ms records={records.size}"
  let startSibling ← if doProfile then IO.monoMsNow else pure 0
  let out := applySiblingData rootIds records
  if doProfile then
    let stopSibling ← IO.monoMsNow
    IO.eprintln s!"[lean-kg profile {stopSibling}ms] extractTacticsFromSyntax: siblingData elapsed={stopSibling - startSibling}ms"
  pure (out, initialId)

end LeanKg
