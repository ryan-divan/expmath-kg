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
-- Walk the InfoTree
-- ---------------------------------------------------------------------------

partial def walkInfoTree
    (srcCtx    : SourceContext)
    (cmdId     : String)
    (cmdIdx    : Nat)
    (depth     : Nat)
    (treeDepth : Nat)
    (parentId? : Option String)
    (declName? : Option String)
    (ctx?      : Option ContextInfo)
    (tree      : InfoTree)
    (includeExprs : Bool := false)
    (includeWrapperTactics : Bool := false)
    (haveSeenNonEmptyBeforeGoals : Bool)
    : InfoTreeM Unit := do
  if treeDepth > maxTreeRecursionDepth then return ()
  match tree with
  | .hole _ => pure ()
  | .context partialCtx subtree =>
    let merged? := partialCtx.mergeIntoOuter? ctx?
    walkInfoTree srcCtx cmdId cmdIdx depth (treeDepth + 1) parentId? declName? merged? subtree includeExprs includeWrapperTactics haveSeenNonEmptyBeforeGoals
  | .node info children =>
    let ctx? := info.updateContext? ctx?
    -- PersistentArray is not directly ForIn-iterable - convert first
    let childArr := children.toArray
    match info with
    | .ofTacticInfo tinfo =>
      match ctx? with
      | none =>
        for child in childArr do
          walkInfoTree srcCtx cmdId cmdIdx (depth + 1) (treeDepth + 1) parentId? declName? ctx? child includeExprs includeWrapperTactics haveSeenNonEmptyBeforeGoals
      | some ctxInfo =>
        let cls := classifyTactic tinfo.stx
        if !includeWrapperTactics && !cls.isUserFacing then
          unless shouldSkipGeneratedSubtree tinfo.stx do
            for child in childArr do
              walkInfoTree srcCtx cmdId cmdIdx depth (treeDepth + 1) parentId? declName? (some ctxInfo) child includeExprs includeWrapperTactics haveSeenNonEmptyBeforeGoals
        else
          let idx ← nextIndex
          let t ← liftM (extractTacticInfo srcCtx cmdId cmdIdx idx depth parentId? declName? ctxInfo tinfo includeExprs (not haveSeenNonEmptyBeforeGoals))
          let beforeGoalState := (Array.size t.goalsBefore > 0) || haveSeenNonEmptyBeforeGoals
          let childStartCount := (← get).counter
          for child in childArr do
            walkInfoTree srcCtx cmdId cmdIdx (depth + 1) (treeDepth + 1) (some t.id) declName? (some ctxInfo) child includeExprs includeWrapperTactics beforeGoalState
          let allTactics := (← get).tactics
          let childIds := allTactics.toList.drop childStartCount |>.map (·.id) |>.toArray
          addTactic { t with childIds := childIds }
    | _ =>
      for child in childArr do
        walkInfoTree srcCtx cmdId cmdIdx depth (treeDepth + 1) parentId? declName? ctx? child includeExprs includeWrapperTactics haveSeenNonEmptyBeforeGoals

-- ---------------------------------------------------------------------------
-- Entry point
-- ---------------------------------------------------------------------------

def extractTacticsFromTrees
    (srcCtx    : SourceContext)
    (cmdId     : String)
    (cmdIdx    : Nat)
    (declName? : Option String)
    (trees     : Array InfoTree)
    (includeExprs : Bool := false)
    (includeWrapperTactics : Bool := false)
    : IO (Array TacticRecord) := do
  let mut st : InfoTreeState := {}
  for tree in trees do
    let (_, newSt) ← (walkInfoTree srcCtx cmdId cmdIdx 0 0 none declName? none tree includeExprs includeWrapperTactics false).run st
    st := newSt
  pure st.tactics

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
  source : String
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
      let slice := sourceSliceOf srcCtx tinfo.stx
      out := out.push {
        ctxInfo := ctxInfo
        tinfo := tinfo
        range? := rangeOfSyntax srcCtx.fileMap tinfo.stx
        source := slice.text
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
    : IO (Array GoalRecord × Array GoalRecord) := do
  let before ← extractGoals cand.ctxInfo cand.tinfo.mctxBefore cand.tinfo.goalsBefore includeExprs
  let after  ← extractGoals cand.ctxInfo cand.tinfo.mctxAfter  cand.tinfo.goalsAfter includeExprs
  pure (before, after)

partial def flattenSourceProofNode
    (srcCtx : SourceContext)
    (cmdId : String)
    (cmdIdx : Nat)
    (declName? : Option String)
    (cands : Array TacticInfoCandidate)
    (includeExprs : Bool)
    (parentId? : Option String)
    (depth : Nat)
    (nextIdx : Nat)
    (node : SourceProofNode)
    : IO (Array TacticRecord × Nat × String) := do
  let id := makeTacticId cmdIdx nextIdx
  let mut idx := nextIdx + 1
  let mut childRecords : Array TacticRecord := #[]
  let mut childIds : Array String := #[]
  for child in node.children do
    let (records, nextIdx', childId) ←
      flattenSourceProofNode srcCtx cmdId cmdIdx declName? cands includeExprs (some id) (depth + 1) idx child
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
        extractCandidateGoals cand includeExprs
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
    goalsBefore := goalsBefore
    goalsAfter := goalsAfter
    goalFlag := false
  }
  pure (#[record] ++ childRecords, idx, id)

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
    : IO (Array TacticRecord) := do
  let nodes := collectSourceProofNodes cmdStx
  let cands := collectTacticInfoCandidatesFromTrees srcCtx trees
  let mut idx := 0
  let mut records : Array TacticRecord := #[]
  let mut rootIds : Array String := #[]
  for node in nodes do
    let (nodeRecords, nextIdx, rootId) ←
      flattenSourceProofNode srcCtx cmdId cmdIdx declName? cands includeExprs none 0 idx node
    idx := nextIdx
    rootIds := rootIds.push rootId
    records := records ++ nodeRecords
  pure (applySiblingData rootIds records)

end LeanKg
