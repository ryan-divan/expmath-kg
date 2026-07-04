/-
  LeanKg.Extract.Expr - Convert Lean.Expr and Lean.Level to ExprRecord/LevelRecord.

  Lean v4.29.0 constructor argument orders (differ from what docs might suggest):
  - `Expr.lam (binderName : Name) (domain : Expr) (body : Expr) (binderInfo : BinderInfo)`
  - `Expr.forallE (binderName : Name) (domain : Expr) (body : Expr) (binderInfo : BinderInfo)`
  - `Expr.letE (declName : Name) (type : Expr) (value : Expr) (body : Expr) (nonDep : Bool)`
  All recursive - need `Nonempty` on return types for `partial` to compile.
-/

import LeanKg.Schema.Types
import Lean

namespace LeanKg

open Lean

def defaultMaxDepth : Nat := 100

-- ---------------------------------------------------------------------------
-- Binder info
-- ---------------------------------------------------------------------------

def binderInfoStr : BinderInfo → String
  | .default        => "default"
  | .implicit       => "implicit"
  | .strictImplicit => "strictImplicit"
  | .instImplicit   => "instImplicit"

-- ---------------------------------------------------------------------------
-- Level
-- ---------------------------------------------------------------------------

partial def levelToRecord (maxDepth : Nat) (d : Nat) (l : Level) : LevelRecord :=
  if d == 0 then .truncated 0
  else match l with
  | .zero     => .zero
  | .succ l   => .succ (levelToRecord maxDepth (d - 1) l)
  | .max a b  => .max (levelToRecord maxDepth (d - 1) a) (levelToRecord maxDepth (d - 1) b)
  | .imax a b => .imax (levelToRecord maxDepth (d - 1) a) (levelToRecord maxDepth (d - 1) b)
  | .param n  => .param n.toString
  | .mvar id  => .mvar id.name.toString

-- ---------------------------------------------------------------------------
-- Expr
-- Note: In Lean v4.29.0, lam/forallE have BinderInfo as the LAST argument.
-- ---------------------------------------------------------------------------

partial def exprToRecord (maxDepth : Nat) (d : Nat) (e : Expr) : ExprRecord :=
  if d == 0 then .truncated 0
  else match e with
  | .bvar idx       => .bvar idx
  | .fvar id        => .fvar id.name.toString
  | .mvar id        => .mvar id.name.toString
  | .sort l         => .sort (levelToRecord maxDepth d l)
  | .const n ls     => .const n.toString (ls.map (levelToRecord maxDepth d) |>.toArray)
  | .app fn arg     =>
    .app (exprToRecord maxDepth (d - 1) fn) (exprToRecord maxDepth (d - 1) arg)
  | .lam bn dom body bi   =>
    .lam bn.toString (binderInfoStr bi)
         (exprToRecord maxDepth (d - 1) dom) (exprToRecord maxDepth (d - 1) body)
  | .forallE bn dom body bi =>
    .forall_ bn.toString (binderInfoStr bi)
             (exprToRecord maxDepth (d - 1) dom) (exprToRecord maxDepth (d - 1) body)
  | .letE n t v body _ =>
    .letE n.toString (exprToRecord maxDepth (d - 1) t)
                     (exprToRecord maxDepth (d - 1) v)
                     (exprToRecord maxDepth (d - 1) body)
  | .lit (.natVal n) => .litNat n
  | .lit (.strVal s) => .litStr s
  | .mdata md inner  =>
    -- MData is a KVMap; use KVMap.find to try to get a key, or just use repr
    let key := match md.find `name with
      | some (.ofName n) => n.toString
      | _ => "mdata"
    .mdata key (exprToRecord maxDepth (d - 1) inner)
  | .proj tn i inner =>
    .proj tn.toString i (exprToRecord maxDepth (d - 1) inner)

def toExprRecord (e : Expr) : ExprRecord :=
  exprToRecord defaultMaxDepth defaultMaxDepth e

-- ---------------------------------------------------------------------------
-- Compact surface-level expression AST
--
-- This is deliberately not Lean's kernel Expr tree. It preserves local names,
-- recognizes common human-facing operators, and keeps imported constants as
-- references instead of expanding their definitions.
-- ---------------------------------------------------------------------------

def defaultSurfaceMaxDepth : Nat := 40

def constModule? (env : Environment) (name : Name) : Option String :=
  match env.getModuleIdxFor? name with
  | none => none
  | some idx => env.header.moduleNames[idx.toNat]? |>.map (·.toString)

private def sortName : Level → String
  | .zero => "Prop"
  | .succ .zero => "Type"
  | l => s!"Sort {l}"

private def localNameOf (lctx : LocalContext) (id : FVarId) : String :=
  match lctx.find? id with
  | some decl => decl.userName.toString
  | none => id.name.toString

private def opInfo? (name : Name) (argCount : Nat) : Option (String × Nat) :=
  match name with
  | `Eq => if argCount >= 3 then some ("=", 2) else none
  | `HEq => if argCount >= 4 then some ("≍", 2) else none
  | `Iff => if argCount >= 2 then some ("↔", 2) else none
  | `And => if argCount >= 2 then some ("∧", 2) else none
  | `Or => if argCount >= 2 then some ("∨", 2) else none
  | `Not => if argCount >= 1 then some ("¬", 1) else none
  | `LT.lt => if argCount >= 4 then some ("<", 2) else none
  | `LE.le => if argCount >= 4 then some ("≤", 2) else none
  | `GT.gt => if argCount >= 4 then some (">", 2) else none
  | `GE.ge => if argCount >= 4 then some ("≥", 2) else none
  | `HAdd.hAdd => if argCount >= 6 then some ("+", 2) else none
  | `HSub.hSub => if argCount >= 6 then some ("-", 2) else none
  | `HMul.hMul => if argCount >= 6 then some ("*", 2) else none
  | `HDiv.hDiv => if argCount >= 6 then some ("/", 2) else none
  | `HPow.hPow => if argCount >= 6 then some ("^", 2) else none
  | _ => none

partial def surfaceExprToRecord
    (env : Environment)
    (lctx : LocalContext)
    (maxDepth : Nat)
    (d : Nat)
    (e : Expr)
    : SurfaceExprRecord :=
  if d == 0 then .truncated 0
  else match e with
  | .bvar idx => .bvar idx
  | .fvar id => .ident (localNameOf lctx id)
  | .mvar id => .mvar id.name.toString
  | .sort l => .sort (sortName l)
  | .const n _ => .global_ n.toString (constModule? env n)
  | .app .. =>
    e.withApp fun fn args =>
      match fn with
      | .const n _ =>
        match opInfo? n args.size with
        | some (op, arity) =>
          let shownArgs := args.extract (args.size - arity) args.size
          .op op (shownArgs.map (surfaceExprToRecord env lctx maxDepth (d - 1)))
        | none =>
          .app (.global_ n.toString (constModule? env n))
            (args.map (surfaceExprToRecord env lctx maxDepth (d - 1)))
      | _ =>
        .app (surfaceExprToRecord env lctx maxDepth (d - 1) fn)
          (args.map (surfaceExprToRecord env lctx maxDepth (d - 1)))
  | .lam bn dom body bi =>
    .binder "lambda" bn.toString (binderInfoStr bi)
      (surfaceExprToRecord env lctx maxDepth (d - 1) dom)
      (surfaceExprToRecord env lctx maxDepth (d - 1) body)
  | .forallE bn dom body bi =>
    if body.hasLooseBVar 0 then
      .binder "forall" bn.toString (binderInfoStr bi)
        (surfaceExprToRecord env lctx maxDepth (d - 1) dom)
        (surfaceExprToRecord env lctx maxDepth (d - 1) body)
    else
      .op "→" #[
        surfaceExprToRecord env lctx maxDepth (d - 1) dom,
        surfaceExprToRecord env lctx maxDepth (d - 1) body
      ]
  | .letE n t v body _ =>
    .letE n.toString
      (surfaceExprToRecord env lctx maxDepth (d - 1) t)
      (surfaceExprToRecord env lctx maxDepth (d - 1) v)
      (surfaceExprToRecord env lctx maxDepth (d - 1) body)
  | .lit (.natVal n) => .litNat n
  | .lit (.strVal s) => .litStr s
  | .mdata _ inner => surfaceExprToRecord env lctx maxDepth (d - 1) inner
  | .proj tn i inner =>
    .proj tn.toString i (surfaceExprToRecord env lctx maxDepth (d - 1) inner)

def toSurfaceExprRecord (env : Environment) (lctx : LocalContext) (e : Expr) : SurfaceExprRecord :=
  surfaceExprToRecord env lctx defaultSurfaceMaxDepth defaultSurfaceMaxDepth e

partial def surfaceExprStr : SurfaceExprRecord → String
  | .ident n => n
  | .global_ n _ => n
  | .sort n => n
  | .litNat n => toString n
  | .litStr s => s!"\"{s}\""
  | .app fn args => s!"({surfaceExprStr fn} {String.intercalate " " (args.toList.map surfaceExprStr)})"
  | .op "¬" args =>
    match args[0]? with
    | some a => s!"¬{surfaceExprStr a}"
    | none => "¬"
  | .op op args =>
    match args.toList with
    | [a, b] => s!"({surfaceExprStr a} {op} {surfaceExprStr b})"
    | xs => s!"({op} {String.intercalate " " (xs.map surfaceExprStr)})"
  | .binder kind n _ dom body => s!"({kind} {n} : {surfaceExprStr dom}, {surfaceExprStr body})"
  | .letE n t v b => s!"(let {n} : {surfaceExprStr t} := {surfaceExprStr v}; {surfaceExprStr b})"
  | .proj _ i e => s!"({surfaceExprStr e}.{i})"
  | .mvar n => s!"?{n}"
  | .bvar idx => s!"#{idx}"
  | .truncated _ => "…"

-- ---------------------------------------------------------------------------
-- Safe pure expression pretty-printer (no MetaM - never crashes)
-- Meta.ppExpr crashes on structure types (And, Prod, etc.) when the
-- delaborator tries to reconstruct struct literal notation.  This formatter
-- avoids MetaM entirely and is safe to call anywhere.
-- ---------------------------------------------------------------------------

private def safeLevel : Level → String
  | .zero         => "Prop"
  | .succ .zero   => "Type"
  | .succ l       => s!"(Sort {safeLevel l})"
  | .max a b      => s!"(max {safeLevel a} {safeLevel b})"
  | .imax a b     => s!"(imax {safeLevel a} {safeLevel b})"
  | .param n      => n.toString
  | .mvar id      => s!"?{id.name}"

partial def safeExprStr (e : Expr) (d : Nat := 20) : String :=
  if d == 0 then "…" else
  match e with
  | .bvar n           => s!"#{n}"
  | .fvar id          => id.name.toString
  | .mvar id          => s!"?{id.name}"
  | .sort l           => safeLevel l
  | .const n _        => n.toString
  | .app fn arg       =>
    s!"({safeExprStr fn (d-1)} {safeExprStr arg (d-1)})"
  | .lam bn dom body bi =>
    let pfx := if bi == .implicit then s!"fun \{{bn} : {safeExprStr dom (d-1)}} =>"
               else s!"fun ({bn} : {safeExprStr dom (d-1)}) =>"
    s!"{pfx} {safeExprStr body (d-1)}"
  | .forallE bn dom body bi =>
    let dom' := safeExprStr dom (d-1)
    let body' := safeExprStr body (d-1)
    if body.hasLooseBVar 0 then
      let pfx := match bi with
        | .implicit => s!"\{{bn} : {dom'}} → "
        | _         => s!"({bn} : {dom'}) → "
      s!"{pfx}{body'}"
    else
      s!"{dom'} → {body'}"
  | .letE n t v body _ =>
    s!"let {n} : {safeExprStr t (d-1)} := {safeExprStr v (d-1)}; {safeExprStr body (d-1)}"
  | .lit (.natVal n)  => toString n
  | .lit (.strVal s)  => s!"\"{s}\""
  | .mdata _ inner    => safeExprStr inner (d-1)
  | .proj _ i inner   => s!"({safeExprStr inner (d-1)}.{i})"

end LeanKg
