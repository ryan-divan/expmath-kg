# Lean 4 Internal API Notes (v4.29.0)

Notes for agentic coding sessions interacting with Lean 4 internals.
All notes are specific to `leanprover/lean4:v4.29.0` unless noted.

---

## Keywords that cannot be used as identifiers

- `meta` — meta-level programming keyword; use `exMeta`, `mdata`, `md`, etc.
- `prefix` — notation keyword; use `pre`, `pfx`
- `forall` — type keyword; use `forall_` as a constructor name
- `match` — pattern keyword (no alternate needed in identifiers, just avoid)

---

## Do Notation Pitfalls

### `let x ← try ... catch` is NOT valid
In Lean 4 do notation, `try ... catch` is a statement, not an expression.
You cannot bind its result with `let x ←`.

**Wrong:**
```lean
let x ← try pure (← someAction) catch _ => pure default
```

**Right:** Extract a helper function:
```lean
private def tryIO (act : IO α) : IO (Option α) :=
  try (some <$> act) catch _ => pure none

-- then in do block:
let xOpt ← tryIO someAction
```

### Multi-line `if-then-return` without `else` breaks subsequent `do` statements
When an `if-then` block (without `else`) inside a `do` block contains `return`,
Lean may not parse subsequent `let` bindings as part of the same `do` block.

**Wrong:**
```lean
def f : IO UInt32 := do
  if cond then
    IO.eprintln "error"
    return 1         -- multi-line then body with return
  let x ← nextAction   -- Lean may not see this inside do
```

**Right:** Use `match` with both arms, or a helper function:
```lean
def f : IO UInt32 := do
  match condOpt with
  | none =>
    IO.eprintln "error"
    return 1
  | some x =>
    let y ← nextAction x
    return y
```

### Match arm bodies must be indented MORE than the `|`
After `| pattern =>`, the body MUST be indented relative to the `|`.
Code at the same indentation level as `|` is NOT part of the arm.

**Wrong (body at same column as `|`):**
```lean
match x with
| none => return 0
| some v =>
let y = v + 1   -- NOT in the arm; Lean sees this as outside do block
```

**Right (body indented under arm):**
```lean
match x with
| none => return 0
| some v =>
  let y := v + 1   -- 2 extra spaces; inside the arm
  return y
```

### Blank lines after `| arm =>` terminate the arm body
Never put a blank line between `| pattern =>` and the first statement of its body.

---

## Type API Differences in v4.29.0

### `String.Pos` vs `String.Pos.Raw`
- `String.Pos` is the Unicode char-based position type
- `String.Pos.Raw` (`Nat`) is the byte-offset type used in parser positions
- `FileMap` methods use `String.Pos.Raw` for byte offsets
- `sourcePositionOfRaw (fm : FileMap) (pos : String.Pos.Raw)` — use this helper

### `Substring.toString` is deprecated
Use `Substring.Raw.toString sub` for a `Substring.Raw`.
`Substring.Raw { str : String, startPos : String.Pos.Raw, stopPos : String.Pos.Raw }`

### `String.drop` returns `String.Slice`, not `String`
Must call `.toString` on the result:
```lean
let s := "hello".drop 2 |>.toString  -- "llo"
```

### `String.trim` and `String.mk` are deprecated
- `String.trim` → manual `List.dropWhile Char.isWhitespace` on `.toList`
- `String.mk` → `String.ofList`

### `SourceInfo` is an inductive, not a struct
Do not access `.pos` directly. Use methods:
```lean
SourceInfo.getPos? (si : SourceInfo) : Option String.Pos.Raw
SourceInfo.getTailPos? (si : SourceInfo) : Option String.Pos.Raw
```

### `Message.pos` is `Lean.Position` (line/col), not `String.Pos.Raw`
Convert: `fileMap.ofPosition msg.pos : String.Pos.Raw`

---

## `Expr` Constructor Argument Order (v4.29.0)

```lean
Expr.lam    (bn : Name) (dom : Expr) (body : Expr) (bi : BinderInfo)  -- BI LAST
Expr.forallE (bn : Name) (dom : Expr) (body : Expr) (bi : BinderInfo) -- BI LAST
Expr.letE   (n : Name) (t : Expr) (v : Expr) (b : Expr) (nonDep : Bool) -- 5 args
```
BinderInfo is the LAST argument for `lam` and `forallE`.

---

## `PartialContextInfo` and `InfoTree` Walking

```lean
-- Correct walk pattern:
| .context partialCtx subtree =>
  let merged? := partialCtx.mergeIntoOuter? ctx?
  walk merged? subtree
| .node info children =>
  let ctx? := info.updateContext? ctx?
  -- children is PersistentArray — NOT directly ForIn-iterable!
  let childArr := children.toArray
  for child in childArr do walk ctx? child
```

Key facts:
- `PartialContextInfo.mergeIntoOuter?` (NOT `ContextInfo.mergeIntoOuter?`)
- `Info.updateContext?` returns `Option ContextInfo`
- `PersistentArray` requires `.toArray` before `for` loops

---

## Goal Extraction from `TacticInfo`

```lean
ContextInfo.runMetaM (ci : ContextInfo) (lctx : LocalContext) (m : MetaM α) : IO α
```

Pattern for extracting goals:
```lean
match ctx? with
| none => pure #[]
| some ctxInfo =>
  for mvarId in tinfo.goalsBefore do
    let goalOpt ← ctxInfo.runMetaM {} (getGoalInfo mvarId)
    ...
```

To get type/hyps of a goal:
```lean
Meta.getMVarDecl mvarId  -- in MetaM; returns MetavarDecl
mvDecl.type              -- the goal type as Expr
mvDecl.lctx              -- the local context
```

For pretty-printing:
```lean
Meta.ppExpr e  -- MetaM; returns Format
-- Run in IO via CoreM:
let result ← ((Meta.ppExpr e).run {} {}).run coreCtx coreState).toBaseIO
```

---

## Pretty-printing Expr in IO (not in MetaM)

```lean
private def ppExprIO (env : Environment) (e : Expr) : IO String := do
  let coreCtx : Core.Context := {
    options  := {}
    fileName := "lean-kg"
    fileMap  := FileMap.ofString ""
  }
  let coreState : Core.State := { env := env }
  let result ← ((Meta.ppExpr e).run {} {} |>.run coreCtx coreState).toBaseIO
  match result with
  | .error _ => pure "<pp-error>"
  | .ok ((fmt, _), _) => pure (Format.pretty fmt)
```

---

## `Json` API (v4.29.0 / Std)

### `Json.obj` wraps `Std.TreeMap.Raw`
To extract key-value pairs from a `Json.obj`:
```lean
| .obj kvs => kvs.toList.map (fun (k, v) => (k, v))
```

### Building JSON objects
Use `Json.mkObj (fields : List (String × Json))`:
```lean
def fieldsToJson (fs : List (String × Json)) : Json := Json.mkObj fs
```
All values must be `Json`; use helpers:
```lean
private def jstr (s : String) : Json := .str s
private def jnat (n : Nat)    : Json := .num n
private def jbool (b : Bool)  : Json := .bool b
```

### `Array.concatMap` does not exist
Use `foldl` with `++`:
```lean
-- Instead of: arr.concatMap (·.field)
arr.foldl (fun acc r => acc ++ r.field) #[]
```

---

## `Lean.NameSet` (Name sets without Std)

```lean
-- RBTree with Name.quickCmp
let s : Lean.NameSet := {}
let s' := s.insert name
s'.contains name  -- Bool
s'.toList         -- List Name
```
Available without `import Std`. Used for set operations on `Name`.

---

## `MessageLog` in v4.29.0

```lean
-- CORRECT:
MessageLog.toArray : MessageLog → Array Message
-- DEPRECATED:
MessageLog.msgs    -- do not use
```

---

## Frontend Pipeline (Per-Command Processing)

```lean
-- 1. Parse
let parserCtx := Parser.ParserModuleContext.mk cmdState.env {} Name.anonymous []
let stx ← Parser.parseCommand inputCtx parserCtx cmdState.parserState
-- check EOF: stx.isOfKind `Lean.Parser.Command.eoi  (NOT Module.eoi!)

-- 2. Elaborate
let ctx : Command.Context := {
  fileName := srcCtx.srcFilePath.toString
  fileMap  := srcCtx.fileMap
  snap?    := none
  cancelTk? := none
}
let s_ref ← IO.mkRef cmdStateAfter
let result ← (Command.elabCommand stx).run ctx s_ref
-- result : EIO Exception CommandState
let cmdStateAfter : Command.State ← match result with
  | .ok _ => s_ref.get
  | .error e => throw e

-- 3. Extract info trees
let infoTrees := cmdStateAfter.infoState.trees

-- 4. Reset info state between commands (important!)
let cmdState := { cmdStateAfter with infoState := {} }
```

### `parseHeader` is `IO` in v4.29.0
```lean
let (_, inputCtx) ← Parser.parseHeader inputCtx  -- must await
```

### `Command.Context` in v4.29.0 has no `tacticCache?` field
Only: `fileName`, `fileMap`, `snap?`, `cancelTk?`

---

## `partial` Functions and `Nonempty`

Lean 4 requires `Nonempty α` instance for `partial def f : α`.
Inductive types with recursive `partial` functions must derive `Nonempty`:

```lean
inductive ExprRecord where
  | bvar : Nat → ExprRecord
  | app : ExprRecord → ExprRecord → ExprRecord
  -- ...
  deriving Nonempty

partial def toExprRecord : Expr → ExprRecord := ...  -- requires Nonempty ExprRecord
```

---

## `ReducibilityHints` has no `ToString` instance

Must pattern-match manually:
```lean
let s := match d.hints with
  | .opaque    => "opaque"
  | .abbrev    => "abbrev"
  | .regular n => s!"regular({n})"
```

---

## `System.FilePath` vs `FilePath`

Always use the full `System.FilePath` in struct fields to avoid universe-level errors:
```lean
structure FrontendConfig where
  projectRoot : System.FilePath  -- NOT: FilePath
  sourceFile  : System.FilePath
```

Field names that shadow the type name cause issues too:
```lean
-- BAD: field named `filePath` when type is `System.FilePath`
-- GOOD: name it `srcFilePath` or similar
```

---

## `Lean.findDocString?`

```lean
Lean.findDocString? (env : Environment) (name : Name) : IO (Option String)
-- optParam declRanges := false  (third arg, usually omit)
```

---

## Tactic Macro Registration and Fallbacks (v4.29.0)

### Why olean tactic macros are absent at runtime

When lean-kg processes a file via `importModules`, olean-imported tactic macros (defined with
`macro` or `macro_rules` in `Init/Tactics.lean`) appear with **0 entries** in both:
- `Lean.Elab.macroAttribute.getEntries env kind`
- `Lean.Elab.Tactic.tacticElabAttribute.getEntries env kind`

Tactics defined as C++ builtins (`@[builtin_tactic]` in Lean core, e.g. `constructor`,
`trivial`, `exact`) DO have entries in `tacticElabAttribute` and elaborate correctly.

`evalTactic` path (file: `Lean/Elab/Tactic/Basic.lean`):
```lean
let evalFns := tacticElabAttribute.getEntries (← getEnv) stx.getKind
let macros  := macroAttribute.getEntries (← getEnv) stx.getKind
if evalFns.isEmpty && macros.isEmpty then
  throwErrorAt stx "Tactic `{stx.getKind}` has not been implemented"
-- ...
expandEval s macros evalFns #[]
-- throwExs [] → "Unexpected syntax" if macros existed but all returned unsupportedSyntax
```

### Why `@[builtin_macro K]` fails for tactic macro kinds

`@[builtin_macro K]` (and `@[builtin_tactic K]`) call `checkSyntaxNodeKind K` at compile time:
```lean
-- Lean/Elab/Util.lean
def checkSyntaxNodeKind (k : SyntaxNodeKind) : AttrM Unit := do
  let env ← getEnv
  if k == choiceKind || Parser.isValidSyntaxNodeKind env k then pure ()
  else throwError "invalid syntax node kind `{k}`"
```

`isValidSyntaxNodeKind` checks `Parser.parserExtension.getState env).kinds`.
Tactic kinds from `macro` definitions (e.g. `«tactic_<;>_»`) are NOT in this set even after
olean import. Only `syntax` and `@[builtin_parser]` kinds are registered there.

### Confirmed syntax kinds for failing tactics (v4.29.0)

| Tactic | Actual `stx.getKind` | Source in Init |
|--------|----------------------|----------------|
| `t1 <;> t2` | `Lean.Parser.Tactic.«tactic_<;>_»` | `macro:1 x:tactic " <;> " y:tactic:2 : tactic` |
| `rw [...]` | `Lean.Parser.Tactic.rwSeq` | `macro (name := rwSeq) "rw " ...` |
| `have h : T := e` | TBD (check with parse script) | `syntax "have" letConfig letDecl : tactic` |

Verified with `/tmp/FindTacticKind.lean` — parse `example : True ∧ True := by constructor <;> trivial`
and walk the syntax tree.

### Fix: `builtin_initialize` + `addBuiltin`

`KeyedDeclsAttribute.addBuiltin` adds directly to `tableRef` WITHOUT calling
`checkSyntaxNodeKind`. `tableRef` is read by `mkInitial` so entries appear in every
`env` created by `importModules`.

```lean
-- In a module with `import Lean`:
private def myTacticFallback : Lean.Macro := fun stx => do
  unless stx.isOfKind `Lean.Parser.Tactic.«tactic_<;>_» do Lean.Macro.throwUnsupported
  let x : Lean.TSyntax `tactic := ⟨stx.getArg 0⟩
  let y : Lean.TSyntax `tactic := ⟨stx.getArg 2⟩
  `(tactic| focus ($x:tactic; all_goals $y:tactic))

builtin_initialize
  Lean.Elab.macroAttribute.addBuiltin
    `Lean.Parser.Tactic.«tactic_<;>_» myTacticFallback
```

**Critical**: The expansion target (`focus`, `all_goals`) must ALSO have working evaluators.
Check with `tacticElabAttribute.getEntries env `Lean.Parser.Tactic.focus`.

### `macroAttribute` location

```lean
-- Lean/Elab/Util.lean, namespace Lean.Elab:
builtin_initialize macroAttribute : KeyedDeclsAttribute Macro ← mkMacroAttribute decl_name%
```

Full qualified name: `Lean.Elab.macroAttribute`.
`addBuiltin` signature: `addBuiltin (attr : KeyedDeclsAttribute γ) (key : SyntaxNodeKind) (val : γ) : IO Unit`

---

## Lake and Toolchain

### `lean-toolchain` file
```
leanprover/lean4:v4.29.0
```
One line, no trailing spaces. This pins the entire project.

### `lakefile.toml` minimal structure
```toml
name = "lean-kg"
version = "0.1.0"
defaultTargets = ["lean-kg"]

[[lean_lib]]
name = "LeanKg"

[[lean_exe]]
name = "lean-kg"
root = "Main"

[[lean_exe]]
name = "lean-kg-test"
root = "Tests.Main"
```
No Std4 or Mathlib dependencies needed for pure Lean/Lake/core usage.
