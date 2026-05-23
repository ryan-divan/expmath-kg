/-
  LeanKg.Frontend.Source — Source file reading, position mapping, slicing.

  Lean v4.29.0 API notes:
  - Byte positions are `String.Pos.Raw` (not `String.Pos`)
  - `String.Pos.Raw.byteIdx : String.Pos.Raw → Nat`
  - `FileMap.toPosition (fm : FileMap) (pos : String.Pos.Raw) : Position`
  - `Syntax.getPos? (stx : Syntax) (canonicalOnly := false) : Option String.Pos.Raw`
  - `FileMap.ofString : String → FileMap`
-/

import LeanKg.Schema.Types
import Lean

namespace LeanKg

open Lean

-- ---------------------------------------------------------------------------
-- Read source file
-- ---------------------------------------------------------------------------

def readSourceFile (path : System.FilePath) : IO String :=
  IO.FS.readFile path

-- ---------------------------------------------------------------------------
-- Position conversion
-- ---------------------------------------------------------------------------

def sourcePositionOfRaw (fm : FileMap) (pos : String.Pos.Raw) : SourcePosition :=
  let lc := fm.toPosition pos
  { line := lc.line, column := lc.column, byteOffset := pos.byteIdx }

-- ---------------------------------------------------------------------------
-- Source range from Syntax
-- ---------------------------------------------------------------------------

def rangeOfSyntax (fm : FileMap) (stx : Syntax) : Option SourceRange :=
  match stx.getPos? true, stx.getTailPos? true with
  | some startPos, some stopPos =>
    some {
      start := sourcePositionOfRaw fm startPos
      stop  := sourcePositionOfRaw fm stopPos
    }
  | _, _ => none

-- ---------------------------------------------------------------------------
-- Source slicing — uses raw byte offsets via Substring.Raw
-- ---------------------------------------------------------------------------

def sliceSource (src : String) (r : SourceRange) : String :=
  let startRaw : String.Pos.Raw := ⟨r.start.byteOffset⟩
  let stopRaw  : String.Pos.Raw := ⟨r.stop.byteOffset⟩
  let sub : Substring.Raw := { str := src, startPos := startRaw, stopPos := stopRaw }
  Substring.Raw.toString sub

-- ---------------------------------------------------------------------------
-- Reprint fallback
-- ---------------------------------------------------------------------------

def reprints (stx : Syntax) : Option String :=
  Syntax.reprint stx

-- ---------------------------------------------------------------------------
-- Source context
-- ---------------------------------------------------------------------------

structure SourceContext where
  srcFilePath : System.FilePath
  source      : String
  fileMap     : FileMap

def buildSourceContext (path : System.FilePath) : IO SourceContext := do
  let source ← readSourceFile path
  let fileMap := FileMap.ofString source
  pure { srcFilePath := path, source, fileMap }

-- ---------------------------------------------------------------------------
-- Slice with origin tracking
-- ---------------------------------------------------------------------------

structure SourceSlice where
  text   : String
  origin : String   -- "slice" | "reprint" | "unknown"

def sourceSliceOf (ctx : SourceContext) (stx : Syntax) : SourceSlice :=
  match rangeOfSyntax ctx.fileMap stx with
  | some r => { text := sliceSource ctx.source r, origin := "slice" }
  | none   =>
    match reprints stx with
    | some s => { text := s, origin := "reprint" }
    | none   => { text := "", origin := "unknown" }

end LeanKg
