/-
  LeanKg.Extract.Goal - Extract GoalRecord and HypothesisRecord from MetaM context.

  Lean v4.29.0:
  - `ContextInfo.runMetaM (ci : ContextInfo) (lctx : LocalContext) (m : MetaM α) : IO α`
  - `TacticInfo.goalsBefore : List MVarId`
  - `TacticInfo.mctxBefore : MetavarContext`
-/

import LeanKg.Schema.Types
import LeanKg.Extract.Expr  -- for safeExprStr
import Lean
import Lean.Elab.InfoTree

namespace LeanKg

open Lean Meta Elab

abbrev SurfaceExprCache := IO.Ref (ExprMap (String × Option SurfaceExprRecord))

def mkSurfaceExprCache : IO SurfaceExprCache :=
  IO.mkRef {}

private def profileEnabled : IO Bool := do
  pure ((← IO.getEnv "LEAN_KG_PROFILE").isSome)

private def profileLog (enabled : Bool) (msg : String) : IO Unit := do
  if enabled then
    let ms ← IO.monoMsNow
    IO.eprintln s!"[lean-kg profile {ms}ms] {msg}"

private def surfaceExprBudget : Nat := 600
private def maxPrettyLength : Nat := 2000

private def truncatePretty (s : String) : String :=
  if s.length <= maxPrettyLength then s else (s.take maxPrettyLength).toString ++ "…"

partial def consumeExprBudget (e : Expr) (fuel : Nat) : Option Nat :=
  if fuel == 0 then none
  else
    let fuel := fuel - 1
    match e with
    | .app fn arg =>
      match consumeExprBudget fn fuel with
      | none => none
      | some fuel => consumeExprBudget arg fuel
    | .lam _ dom body _ =>
      match consumeExprBudget dom fuel with
      | none => none
      | some fuel => consumeExprBudget body fuel
    | .forallE _ dom body _ =>
      match consumeExprBudget dom fuel with
      | none => none
      | some fuel => consumeExprBudget body fuel
    | .letE _ type value body _ =>
      match consumeExprBudget type fuel with
      | none => none
      | some fuel =>
        match consumeExprBudget value fuel with
        | none => none
        | some fuel => consumeExprBudget body fuel
    | .mdata _ inner => consumeExprBudget inner fuel
    | .proj _ _ inner => consumeExprBudget inner fuel
    | _ => some fuel

def surfaceWithinBudget (e : Expr) : Bool :=
  (consumeExprBudget e surfaceExprBudget).isSome

def surfaceOrFallback
    (env  : Environment)
    (lctx : LocalContext)
    (e    : Expr)
    : String × Option SurfaceExprRecord :=
  if surfaceWithinBudget e then
    let stxRec := toSurfaceExprRecord env lctx e
    (truncatePretty (surfaceExprStr stxRec), some stxRec)
  else
    (truncatePretty (safeExprStr e), none)

private def surfaceOrFallbackCached
    (cache? : Option SurfaceExprCache)
    (env    : Environment)
    (lctx   : LocalContext)
    (e      : Expr)
    : IO (String × Option SurfaceExprRecord) := do
  match cache? with
  | none => pure (surfaceOrFallback env lctx e)
  | some cache =>
    let cached := (← cache.get).get? e
    match cached with
    | some result => pure result
    | none =>
      let result := surfaceOrFallback env lctx e
      cache.modify (·.insert e result)
      pure result

-- ---------------------------------------------------------------------------
-- Local context extraction
-- ---------------------------------------------------------------------------

-- Use safeExprStr (from Expr.lean) instead of Meta.ppExpr: the delaborator crashes
-- on structure types (And, Prod, etc.) by trying to reconstruct struct literal syntax.
def extractHypothesis
    (decl : LocalDecl)
    (includeExprs : Bool := false)
    (cache? : Option SurfaceExprCache := none)
    : MetaM HypothesisRecord := do
  match decl with
  | .cdecl _ fvarId userName type bi _ =>
    let type ← instantiateMVars type
    let env ← getEnv
    let lctx ← getLCtx
    let (typePretty, typeSyntax?) ← liftM <| surfaceOrFallbackCached cache? env lctx type
    let typeExpr? := if includeExprs then some (toExprRecord type) else none
    pure {
      fvarId                 := fvarId.name.toString
      userName               := userName.toString
      binderInfo             := binderInfoStr bi
      kind                   := "cdecl"
      isImplementationDetail := decl.isImplementationDetail
      typePretty             := typePretty
      typeSyntax?            := typeSyntax?
      typeExpr?              := typeExpr?
      valuePretty?           := none
      valueSyntax?           := none
      valueExpr?             := none
    }
  | .ldecl _ fvarId userName type value _ _ =>
    let type  ← instantiateMVars type
    let value ← instantiateMVars value
    let env ← getEnv
    let lctx ← getLCtx
    let (typePretty, typeSyntax?) ← liftM <| surfaceOrFallbackCached cache? env lctx type
    let (valuePretty, valueSyntax?) ← liftM <| surfaceOrFallbackCached cache? env lctx value
    let typeExpr? := if includeExprs then some (toExprRecord type) else none
    let valueExpr? := if includeExprs then some (toExprRecord value) else none
    pure {
      fvarId                 := fvarId.name.toString
      userName               := userName.toString
      binderInfo             := "default"
      kind                   := "ldecl"
      isImplementationDetail := decl.isImplementationDetail
      typePretty             := typePretty
      typeSyntax?            := typeSyntax?
      typeExpr?              := typeExpr?
      valuePretty?           := some valuePretty
      valueSyntax?           := valueSyntax?
      valueExpr?             := valueExpr?
    }

def extractLocalContext
    (lctx : LocalContext)
    (includeExprs : Bool := false)
    (cache? : Option SurfaceExprCache := none)
    : MetaM (Array HypothesisRecord) :=
  lctx.decls.toArray.filterMap id
  |>.filter (fun decl => !decl.isImplementationDetail)
  |>.mapM (fun decl => extractHypothesis decl includeExprs cache?)

-- ---------------------------------------------------------------------------
-- Goal extraction
-- ---------------------------------------------------------------------------

def extractGoal
    (ctxInfo : ContextInfo)
    (mctx : MetavarContext)
    (goal : MVarId)
    (includeExprs : Bool := false)
    (cache? : Option SurfaceExprCache := none)
    : IO GoalRecord := do
  match mctx.findDecl? goal with
  | none =>
    pure {
      mvarId       := goal.name.toString
      tag?         := none
      targetPretty := "<unknown goal>"
      targetSyntax? := none
      targetExpr?  := if includeExprs then some (.mvar goal.name.toString) else none
      hypotheses   := #[]
    }
  | some decl =>
    ctxInfo.runMetaM decl.lctx do
      withMCtx mctx do
        let target ← instantiateMVars decl.type
        let env ← getEnv
        let lctx ← getLCtx
        let (targetPretty, targetSyntax?) ← liftM <| surfaceOrFallbackCached cache? env lctx target
        let targetExpr? := if includeExprs then some (toExprRecord target) else none
        let hyps ← extractLocalContext decl.lctx includeExprs cache?
        pure {
          mvarId       := goal.name.toString
          tag?         := if decl.userName.isAnonymous then none else some decl.userName.toString
          targetPretty := targetPretty
          targetSyntax? := targetSyntax?
          targetExpr?  := targetExpr?
          hypotheses   := hyps
        }

def extractGoals
    (ctxInfo : ContextInfo)
    (mctx    : MetavarContext)
    (goals   : List MVarId)
    (includeExprs : Bool := false)
    (cache? : Option SurfaceExprCache := none)
    : IO (Array GoalRecord) := do
  let doProfile ← profileEnabled
  let start ← if doProfile then IO.monoMsNow else pure 0
  let out ← goals.toArray.mapM (fun goal => extractGoal ctxInfo mctx goal includeExprs cache?)
  if doProfile then
    let stop ← IO.monoMsNow
    profileLog doProfile s!"extractGoals: goals={goals.length} elapsed={stop - start}ms"
  pure out

end LeanKg
