/-
  LeanKg.Extract.Declaration - Env diff and ConstantInfo → DeclarationRecord.

  Lean v4.29.0:
  - No `HashSet` in core without Std - use `Lean.NameSet` (RBTree Name Name.quickCmp) for Name sets
  - `Lean.findDocString? : Environment → Name → optParam Bool → IO (Option String)`
  - `Meta.ppExpr` must be run through CoreM/IO via `.run {} {} |>.run coreCtx coreState |>.toBaseIO`
  - `Expr.lam (bn : Name) (dom : Expr) (body : Expr) (bi : BinderInfo)` - BinderInfo is LAST
  - `Expr.forallE (bn : Name) (dom : Expr) (body : Expr) (bi : BinderInfo)` - BinderInfo is LAST
  - `Expr.letE (n : Name) (t : Expr) (v : Expr) (b : Expr) (nonDep : Bool)`
-/

import LeanKg.Schema.Types
import LeanKg.Frontend.Source
import LeanKg.Frontend.Driver
import LeanKg.Extract.Expr
import Lean

namespace LeanKg

open Lean

-- ---------------------------------------------------------------------------
-- Env diff
-- ---------------------------------------------------------------------------

def envDiff (envBefore envAfter : Environment) : Array Name :=
  let beforeSet : Lean.NameSet :=
    envBefore.constants.foldStage2 (fun s n _ => s.insert n) {}
  envAfter.constants.foldStage2 (fun acc n _ =>
    if beforeSet.contains n then acc else acc.push n)
    #[]

-- ---------------------------------------------------------------------------
-- Generated declaration heuristic
--
-- NOTE: this approach is brittle since it relies in a predefined set of
--       strings to find.  TODO: is there a better way?
-- ---------------------------------------------------------------------------

def isGenerated (n : Name) : Bool :=
  let s := n.toString
  s.contains "_match_" ||
  s.endsWith "_rec" ||
  s.endsWith ".rec" ||
  s.endsWith ".casesOn" ||
  s.endsWith ".recOn" ||
  s.endsWith ".brecOn" ||
  s.endsWith ".below" ||
  s.endsWith ".ibelow" ||
  s.endsWith ".ndrec" ||
  s.endsWith ".ndrecOn" ||
  s.endsWith ".noConfusion" ||
  s.endsWith ".noConfusionType" ||
  s.endsWith ".sizeOf_spec" ||
  s.endsWith "._sizeOf_inst" ||
  s.endsWith ".inj" ||
  s.endsWith ".injEq" ||
  s.endsWith ".elim" ||
  s.endsWith ".go" ||
  s.endsWith "ctorElim" ||
  s.endsWith "ctorIdx" ||
  s.contains "._eq_" ||
  s.contains ".match_" ||
  s.contains ".brecOn." ||
  s.contains ".below." ||
  n.isInternal

-- ---------------------------------------------------------------------------
-- Safety string
-- ---------------------------------------------------------------------------

def safetyStr : DefinitionSafety → String
  | .safe    => "safe"
  | .unsafe  => "unsafe"
  | .partial => "partial"

-- ---------------------------------------------------------------------------
-- Dependency extraction - traverse .const nodes
-- Note: Expr.lam/forallE have BinderInfo as the LAST argument in v4.29.0
-- Depth-limited to prevent native stack overflow on deeply nested types.
-- ---------------------------------------------------------------------------

private def maxDepsDepth : Nat := 500

partial def collectDeps (e : Expr) (acc : Lean.NameSet) (d : Nat := maxDepsDepth) : Lean.NameSet :=
  if d == 0 then acc
  else match e with
  | .const n _          => acc.insert n
  | .app fn arg         => collectDeps arg (collectDeps fn acc (d - 1)) (d - 1)
  | .lam _ dom body _   => collectDeps body (collectDeps dom acc (d - 1)) (d - 1)
  | .forallE _ dom body _ => collectDeps body (collectDeps dom acc (d - 1)) (d - 1)
  | .letE _ t v body _  => collectDeps body (collectDeps v (collectDeps t acc (d - 1)) (d - 1)) (d - 1)
  | .mdata _ inner      => collectDeps inner acc (d - 1)
  | .proj _ _ inner     => collectDeps inner acc (d - 1)
  | _                   => acc

def extractDependencies (type : Expr) : Array String :=
  (collectDeps type {}).toList.map (·.toString) |>.toArray

def moduleOfConst? (env : Environment) (name : Name) : Option String :=
  match env.getModuleIdxFor? name with
  | none => none
  | some idx => env.header.moduleNames[idx.toNat]? |>.map (·.toString)

def extractDependencyRefs (env : Environment) (type : Expr) : Array ReferenceRecord :=
  (collectDeps type {}).toList.map (fun name => {
    name    := name.toString
    module? := moduleOfConst? env name
  }) |>.toArray

-- ---------------------------------------------------------------------------
-- Proof-term dependencies - the elaborated value of a def/theorem/opaque is
-- the compiled output of every tactic in the proof, already resolved to
-- fully-qualified `.const` nodes. Walking it (instead of tactic Syntax) gives
-- exact/apply/simp/etc. dependencies for free, fully resolved, with no need
-- to parse tactic syntax or search Mathlib source.
--
-- Filtering (self-reference + isGenerated) happens on the real `Lean.Name`,
-- before stringification - `isGenerated`'s `n.isInternal` check (which is
-- what catches compiler-synthesized names like `_private...._simp_2`) only
-- works on a genuine hierarchical `Name`, not a flattened `String`.
-- ---------------------------------------------------------------------------

def valueOf? : ConstantInfo → Option Expr
  | .thmInfo t    => some t.value
  | .defnInfo d   => some d.value
  | .opaqueInfo o => some o.value
  | _             => none

-- ---------------------------------------------------------------------------
-- Statement/proof source split - locate the declaration's *value* syntax
-- node (`:= expr`, `| pat => expr` equations, or `where field := ..`) within
-- the command's Syntax, so the surrounding source text can be sliced into
-- "everything before it" (the statement, as written) and the node's own text
-- (the proof/definition body, as written).
--
-- Only attempted when the command contains exactly one such node. A command
-- can introduce more than one declaration (e.g. `mutual` blocks), and there
-- is no reliable way to attribute a given value node to a specific name in
-- that case, so callers should fall back to treating the whole command
-- source as the statement with no proof, matching prior behaviour.
-- ---------------------------------------------------------------------------

private def declValKinds : Array Lean.SyntaxNodeKind :=
  #[`Lean.Parser.Command.declValSimple,
    `Lean.Parser.Command.declValEqns,
    `Lean.Parser.Command.whereStructInst]

private partial def collectNodesOfKinds (kinds : Array Lean.SyntaxNodeKind) :
    Syntax → Array Syntax
  | stx@(.node _ kind args) =>
    let acc := if kinds.contains kind then #[stx] else #[]
    args.foldl (fun acc s => acc ++ collectNodesOfKinds kinds s) acc
  | _ => #[]

def findDeclValNode? (cmdStx : Syntax) : Option Syntax :=
  match collectNodesOfKinds declValKinds cmdStx with
  | #[node] => some node
  | _       => none

def extractProofDependencies (selfName : Name) (value : Expr) : Array String :=
  (collectDeps value {}).toList.filter (fun n => n ≠ selfName && !isGenerated n)
    |>.map (·.toString) |>.toArray

def extractProofDependencyRefs (env : Environment) (selfName : Name) (value : Expr) :
    Array ReferenceRecord :=
  (collectDeps value {}).toList.filter (fun n => n ≠ selfName && !isGenerated n)
    |>.map (fun name => {
      name    := name.toString
      module? := moduleOfConst? env name
    }) |>.toArray

-- ---------------------------------------------------------------------------
-- ConstantInfo → kind string
-- ---------------------------------------------------------------------------

def constantKind : ConstantInfo → String
  | .axiomInfo _   => "axiom"
  | .defnInfo _    => "def"
  | .thmInfo _     => "theorem"
  | .opaqueInfo _  => "opaque"
  | .quotInfo _    => "quot"
  | .inductInfo _  => "inductive"
  | .ctorInfo _    => "ctor"
  | .recInfo _     => "recursor"

-- Safe, crash-free expression pretty-printer - uses safeExprStr from Expr.lean.
private def ppExprIO (_ : Environment) (e : Expr) : IO String :=
  pure (safeExprStr e)

/-- Fully-explicit pretty-printed type, emitted as `typeFull`.

`Meta.ppExpr` with `pp.notation := false`: the delaborator supplies real binder
names instead of de Bruijn indices and suppresses instance plumbing, while
disabling notation prints constants by name (`LE.le`, `HMul.hMul`) rather than
as `≤` / `*`.  Compare, for the same declaration:

    type_pretty       (forall a : Nat, (((OfNat.ofNat Nat 4 (instOfNatNat 4)) ≤ #0) → …
    typeFull          ∀ {a : Nat}, LE.le 4 a → LE.le (HMul.hMul 16 a) (HPow.hPow a 3)

The type is already elaborated in the environment, so this is a printing pass
rather than a second elaboration.  It is run through CoreM per the file header,
and it FALLS BACK to `safeExprStr` on any exception because the delaborator is
documented to crash on some structure types (see `Extract/Expr.lean`); a crash
here must degrade one declaration, never abort a module. -/
private def ppExprFullIO (env : Environment) (e : Expr) : IO String := do
  let opts : Options := ({} : Options).setBool `pp.notation false
  let coreCtx : Core.Context :=
    { fileName := "<leankg>", fileMap := default, options := opts }
  let coreState : Core.State := { env := env }
  match ← (((Meta.ppExpr e).run {} {}).run coreCtx coreState).toBaseIO with
  | .ok ((fmt, _), _) => pure (toString fmt)
  | .error _          => pure (safeExprStr e)

-- ---------------------------------------------------------------------------
-- Extract DeclarationRecord
-- ---------------------------------------------------------------------------

def extractDeclaration
    (cmdId        : String)
    (declId       : String)
    (name         : Name)
    (ci           : ConstantInfo)
    (env          : Environment)
    (includeValues : Bool)
    (includeExprs  : Bool := false)
    (declRange?    : Option SourceRange := none)
    (declSource?   : Option String := none)
    (statementSource? : Option String := none)
    (proofSource?     : Option String := none)
    : IO DeclarationRecord := do
  let typeSyntax := toSurfaceExprRecord env {} ci.type
  let typePretty ←
    if isGenerated name then pure (toString ci.type)
    else pure (surfaceExprStr typeSyntax)
  let typeFull ← ppExprFullIO env ci.type
  let typeExpr? := if includeExprs then some (toExprRecord ci.type) else none
  let valueExpr? : Option ExprRecord :=
    if includeValues then
      match ci with
      | .defnInfo d   => some (toExprRecord d.value)
      | .thmInfo t    => some (toExprRecord t.value)
      | .opaqueInfo o => some (toExprRecord o.value)
      | _             => none
    else
      none
  let deps := extractDependencies ci.type
  let depRefs := extractDependencyRefs env ci.type
  let proofDeps := (valueOf? ci).map (extractProofDependencies name) |>.getD #[]
  let proofDepRefs := (valueOf? ci).map (extractProofDependencyRefs env name) |>.getD #[]
  let levelParams := ci.levelParams.map (·.toString) |>.toArray
  let safety? : Option String := match ci with
    | .defnInfo d => some (safetyStr d.safety)
    | _           => none
  let reducibility? : Option String := match ci with
    | .defnInfo d => some (match d.hints with
      | .opaque    => "opaque"
      | .abbrev    => "abbrev"
      | .regular n => s!"regular({n})")
    | _ => none
  let docString? ← Lean.findDocString? env name
  pure {
    id            := declId
    name          := name.toString
    commandId     := cmdId
    kind          := constantKind ci
    range?        := declRange?
    source?       := declSource?
    statementSource? := statementSource?
    proofSource?      := proofSource?
    docString?    := docString?
    attributes    := #[]
    isGenerated   := isGenerated name
    parentName?   := none
    typePretty    := typePretty
    typeFull := typeFull
    typeSyntax?   := some typeSyntax
    typeExpr?     := typeExpr?
    valueExpr?    := valueExpr?
    levelParams   := levelParams
    dependencies  := deps
    dependencyRefs := depRefs
    proofDependencies := proofDeps
    proofDependencyRefs := proofDepRefs
    reducibility? := reducibility?
    safety?       := safety?
  }

end LeanKg
