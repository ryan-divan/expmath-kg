/-
  LeanKg.Cli.Batch - Batch extraction of multiple Lean 4 source files.
-/

import LeanKg.Schema.Types
import LeanKg.Schema.Json
import LeanKg.Frontend.Source
import LeanKg.Frontend.Project
import LeanKg.Frontend.Driver
import LeanKg.Extract.Command
import LeanKg.Extract.Metadata
import LeanKg.Cli.Main
import Lean

namespace LeanKg.Cli.Batch

open Lean LeanKg

-- ---------------------------------------------------------------------------
-- Help text
-- ---------------------------------------------------------------------------

def batchHelpText : String :=
"lean-kg batch - Batch extract multiple Lean 4 source files

Usage:
  lean-kg batch --root PROJECT_ROOT --dir DIR [options]

Options:
  --root PATH           Project root directory (required)
  --dir  PATH           Directory to scan for .lean files (required)
  --output-dir PATH     Directory for output files (default: same as --dir)
  --format jsonl|json   Output format (default: jsonl)
  --allow-errors        Continue on Lean elaboration errors per file
  --include-internal-exprs
                       Include Lean kernel Expr JSON for declarations and goals
  --resume              Skip files where output already exists
  --help                Show this help"

-- ---------------------------------------------------------------------------
-- Arg types
-- ---------------------------------------------------------------------------

structure BatchArgs where
  projectRoot  : String := ""
  scanDir      : String := ""
  outputDir?   : Option String := none
  format       : String := "jsonl"
  allowErrors  : Bool := false
  includeInternalExprs : Bool := false
  resume       : Bool := false

-- ---------------------------------------------------------------------------
-- Arg parser
-- ---------------------------------------------------------------------------

def parseBatchArgs (args : List String) : Except String BatchArgs := do
  let mut a : BatchArgs := {}
  let mut rest := args
  while !rest.isEmpty do
    match rest with
    | "--help"         :: _         => return a
    | "--root"         :: v :: tail => a := { a with projectRoot := v }; rest := tail
    | "--dir"          :: v :: tail => a := { a with scanDir := v };     rest := tail
    | "--output-dir"   :: v :: tail => a := { a with outputDir? := some v }; rest := tail
    | "--format"       :: v :: tail =>
      if v != "jsonl" && v != "json" then throw s!"--format must be 'jsonl' or 'json', got '{v}'"
      a := { a with format := v }; rest := tail
    | "--allow-errors" :: tail => a := { a with allowErrors := true }; rest := tail
    | "--include-internal-exprs" :: tail => a := { a with includeInternalExprs := true }; rest := tail
    | "--resume"       :: tail => a := { a with resume := true }; rest := tail
    | flag :: _ =>
      if flag.startsWith "--" then throw s!"Unknown flag: {flag}"
      else rest := rest.tail!
    | [] => pure ()
  if a.projectRoot.isEmpty then throw "--root is required"
  if a.scanDir.isEmpty     then throw "--dir is required"
  pure a

-- ---------------------------------------------------------------------------
-- File discovery
-- ---------------------------------------------------------------------------

partial def collectLeanFiles (dir : System.FilePath) : IO (Array System.FilePath) := do
  let mut files : Array System.FilePath := #[]
  let entries ← dir.readDir
  for entry in entries do
    let p := entry.path
    if ← p.isDir then
      let sub ← collectLeanFiles p
      files := files ++ sub
    else if p.extension == some "lean" then
      files := files.push p
  return files

-- ---------------------------------------------------------------------------
-- Output path computation
-- ---------------------------------------------------------------------------

def outputPathFor
    (baseDir: System.FilePath)
    (file : System.FilePath)
    (outputDir : System.FilePath)
    (ext : String)
    : System.FilePath :=
  let fileLoc := computeFileLocation baseDir file
  let stem := fileLoc.relPath.fileStem.getD file.toString
  System.mkFilePath (outputDir.components ++ fileLoc.relPath.components.dropLast ++ [stem ++ "." ++ ext])

-- ---------------------------------------------------------------------------
-- Batch result tracking
-- ---------------------------------------------------------------------------

structure BatchSummary where
  total   : Nat := 0
  ok      : Nat := 0
  skipped : Nat := 0
  failed  : Nat := 0

-- ---------------------------------------------------------------------------
-- Process one file in batch mode, returning true on success
-- ---------------------------------------------------------------------------

private def processBatchFile
    (file       : System.FilePath)
    (args       : BatchArgs)
    (inputDir   : System.FilePath)
    (outputDir  : System.FilePath)
    (allCliArgs : Array String)
    : IO Bool := do
  let ext := if args.format == "json" then "json" else "jsonl"
  let outPath := outputPathFor inputDir file outputDir ext
  let extractArgs : ExtractArgs := {
    projectRoot   := args.projectRoot
    sourceFile    := file.toString
    format        := args.format
    outputFile?   := some outPath.toString
    allowErrors   := args.allowErrors
    includeValues := false
    includeInternalExprs := args.includeInternalExprs
    searchPaths   := []
  }
  let exitCode ← runExtractCore extractArgs allCliArgs
  if exitCode != 0 then
    IO.eprintln s!"[lean-kg batch] FAIL ({exitCode}): {file}"
    return false
  IO.eprintln s!"[lean-kg batch] OK: {file} → {outPath}"
  return true

-- ---------------------------------------------------------------------------
-- Core batch logic
-- ---------------------------------------------------------------------------

def runBatchCore (args : BatchArgs) (allCliArgs : Array String) : IO UInt32 := do
  let outputDir : System.FilePath :=
    match args.outputDir? with
    | some d => ⟨d⟩
    | none   => ⟨args.scanDir⟩

  IO.FS.createDirAll outputDir

  let files ← collectLeanFiles ⟨args.scanDir⟩
  if files.isEmpty then
    IO.eprintln s!"[lean-kg batch] No .lean files found in {args.scanDir}"
    return 0

  IO.eprintln s!"[lean-kg batch] Found {files.size} file(s) in {args.scanDir}"

  let mut summary : BatchSummary := { total := files.size }
  for file in files do
    let ext := if args.format == "json" then "json" else "jsonl"
    let outPath := outputPathFor args.scanDir file outputDir ext
    if args.resume && (← outPath.pathExists) then
      IO.eprintln s!"[lean-kg batch] SKIP (resume): {file}"
      summary := { summary with skipped := summary.skipped + 1 }
    else
      let ok ← try processBatchFile file args args.scanDir outputDir allCliArgs
                catch e =>
                  IO.eprintln s!"[lean-kg batch] EXCEPTION: {file}: {e}"
                  pure false
      if ok then
        summary := { summary with ok := summary.ok + 1 }
      else
        summary := { summary with failed := summary.failed + 1 }

  IO.eprintln s!"[lean-kg batch] Done: {summary.ok} ok, {summary.skipped} skipped, {summary.failed} failed / {summary.total} total"
  if summary.ok == 0 && summary.skipped == 0 && summary.failed > 0 then return 1
  return 0

def runBatch (rawArgs : List String) (allCliArgs : Array String) : IO UInt32 := do
  if rawArgs.contains "--help" then
    IO.println batchHelpText
    return 0
  match parseBatchArgs rawArgs with
  | .error msg => IO.eprintln s!"lean-kg batch: {msg}"; return 1
  | .ok args   => runBatchCore args allCliArgs

end LeanKg.Cli.Batch
