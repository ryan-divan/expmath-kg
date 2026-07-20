/-
  LeanKg.Extract.Syntax - Convert Lean.Syntax to SyntaxRecord.

  Lean v4.29.0 SourceInfo is an inductive:
    .original (leading : Substring.Raw) (pos : String.Pos.Raw) (trailing : Substring.Raw) (endPos : String.Pos.Raw)
    .synthetic (pos : String.Pos.Raw) (endPos : String.Pos.Raw) (canonical : Bool)
    .none
  Use SourceInfo.getPos? and getTailPos? (via Syntax.getPos?) rather than
  accessing SourceInfo fields directly - those are on the Syntax node.
-/

import LeanKg.Schema.Types
import LeanKg.Frontend.Source
import Lean

namespace LeanKg

open Lean

def defaultMaxSyntaxDepth : Nat := 50

private def rangeOfSourceInfo (fm : FileMap) (info : SourceInfo) : Option SourceRange :=
  match info.getPos?, info.getTailPos? with
  | some s, some e =>
    some {
      start := sourcePositionOfRaw fm s
      stop  := sourcePositionOfRaw fm e
    }
  | _, _ => none

partial def syntaxToRecord (fm : FileMap) (maxDepth : Nat) (d : Nat) (stx : Syntax) : SyntaxRecord :=
  if d == 0 then .truncated 0
  else match stx with
  | .missing => .missing
  | .atom info val =>
    .atom val (rangeOfSourceInfo fm info)
  | .ident info rawVal val _ =>
    .ident rawVal.toString val.toString (rangeOfSourceInfo fm info)
  | .node info kind args =>
    let children := args.map (syntaxToRecord fm maxDepth (d - 1))
    .node kind.toString (rangeOfSourceInfo fm info) children

def toSyntaxRecord (fm : FileMap) (stx : Syntax) : SyntaxRecord :=
  syntaxToRecord fm defaultMaxSyntaxDepth defaultMaxSyntaxDepth stx

end LeanKg
