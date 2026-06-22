/-
  LeanKg.Cli.Main - Command-line interface for lean-kg.
-/

import LeanKg.Schema.Types
import LeanKg.Schema.Json
import LeanKg.Schema.Validate
import LeanKg.Frontend.Source
import LeanKg.Frontend.Project
import LeanKg.Frontend.Driver
import LeanKg.Extract.Command
import LeanKg.Extract.Metadata
import LeanKg.Schema.Version
import Lean

namespace LeanKg.Cli

open Lean LeanKg

-- ---------------------------------------------------------------------------
-- Help text
-- ---------------------------------------------------------------------------

def helpText : String :=
s!"lean-kg v{extractorVersion} - Lean 4 knowledge graph extractor (Lean v{expectedLeanVersion})

Usage:
  lean-kg extract [options]
  lean-kg batch [options]
  lean-kg validate <file.jsonl>
  lean-kg --help"

def extractHelpText : String :=
"lean-kg extract - Extract a Lean 4 source file

Usage:
  lean-kg extract --root PROJECT_ROOT --file FILE [options]

Options:
  --root PATH           Project root directory (required)
  --file PATH           Source file to extract (required)
  --format jsonl|json   Output format (default: jsonl)
  --output PATH         Output file (default: stdout)
  --allow-errors        Continue on Lean elaboration errors
  --include-values      Include proof/definition value Expr JSON
  --include-internal-exprs
                       Include Lean kernel Expr JSON for declarations and goals
  --search-path PATH    Extra .olean search path (repeatable)
  --help                Show this help"

-- ---------------------------------------------------------------------------
-- Arg types
-- ---------------------------------------------------------------------------

structure ExtractArgs where
  projectRoot   : String := ""
  sourceFile    : String := ""
  moduleName?   : Option String := none
  format        : String := "jsonl"
  outputFile?   : Option String := none
  allowErrors   : Bool := false
  includeValues : Bool := false
  includeInternalExprs : Bool := false
  searchPaths   : List String := []

-- ---------------------------------------------------------------------------
-- Arg parser
-- ---------------------------------------------------------------------------

def parseExtractArgs (args : List String) : Except String ExtractArgs := do
  let mut a : ExtractArgs := {}
  let mut rest := args
  while !rest.isEmpty do
    match rest with
    | "--help"           :: _         => return a
    | "--root"           :: v :: tail => a := { a with projectRoot := v };  rest := tail
    | "--file"           :: v :: tail => a := { a with sourceFile := v };   rest := tail
    | "--module"         :: v :: tail => a := { a with moduleName? := some v }; rest := tail
    | "--format"         :: v :: tail =>
      if v != "jsonl" && v != "json" then throw s!"--format must be 'jsonl' or 'json', got '{v}'"
      a := { a with format := v }; rest := tail
    | "--output"         :: v :: tail => a := { a with outputFile? := some v }; rest := tail
    | "--allow-errors"   :: tail => a := { a with allowErrors := true };   rest := tail
    | "--include-values" :: tail => a := { a with includeValues := true }; rest := tail
    | "--include-internal-exprs" :: tail => a := { a with includeInternalExprs := true }; rest := tail
    | "--no-values"      :: tail => a := { a with includeValues := false }; rest := tail
    | "--search-path"    :: v :: tail => a := { a with searchPaths := a.searchPaths ++ [v] }; rest := tail
    | flag :: _ =>
      if flag.startsWith "--" then throw s!"Unknown flag: {flag}"
      else rest := rest.tail!
    | [] => pure ()
  if a.projectRoot.isEmpty then throw "--root is required"
  if a.sourceFile.isEmpty  then throw "--file is required"
  pure a

-- ---------------------------------------------------------------------------
-- Output helpers
-- ---------------------------------------------------------------------------

def recordLine (sv sf mn recType : String) (j : Json) : String :=
  (jsonlRecordToJson sv sf mn recType j).compress

def fileMkdir (path : System.FilePath) : IO Unit := do
  if let some parent := path.parent then
    IO.FS.createDirAll parent

def writeOutput (content : String) (outputFile? : Option String) : IO Unit :=
  match outputFile? with
  | none   => IO.println content
  | some f => do
    fileMkdir f
    IO.FS.writeFile f (content ++ "\n")

private def profileEnabled : IO Bool := do
  pure ((← IO.getEnv "LEAN_KG_PROFILE").isSome)

private def profileLog (enabled : Bool) (msg : String) : IO Unit := do
  if enabled then
    let ms ← IO.monoMsNow
    IO.eprintln s!"[lean-kg profile {ms}ms] {msg}"

-- ---------------------------------------------------------------------------
-- tryIO: run an IO action, returning None on any exception
-- ---------------------------------------------------------------------------

private def tryIO (act : IO α) : IO (Option α) :=
  try (some <$> act) catch _ => pure none

-- ---------------------------------------------------------------------------
-- Core extraction logic (separated from arg parsing for clarity)
-- ---------------------------------------------------------------------------

-- TODO: we had all tactics printed separately for debugging purposes but that is
--       redundant with the tactics in the commands.  currently commented out in the
--       code below: delete commented out code when we decide we really don't want them
--       emitted separate from the decls ever again.
private def buildOutput
    (args           : ExtractArgs)
    (exMeta         : ExtractionMetadata)
    (commandRecords : Array CommandRecord)
    : IO Unit := do
  let allDecls    := commandRecords.foldl (fun a r => a ++ r.declarations) #[]
  let allTactics  := commandRecords.foldl (fun a r => a ++ r.tactics) #[]
  let allMessages := commandRecords.foldl (fun a r => a ++ r.messages) #[]
  let errorCount  := allMessages.filter (·.severity == "error") |>.size
  let summary : FileSummary := {
    sourceFile       := args.sourceFile
    moduleName       := exMeta.moduleName
    status           := if !args.allowErrors && errorCount > 0 then "error"
                        else if args.allowErrors && errorCount > 0 then "partial"
                        else "ok"
    commandCount     := commandRecords.size
    declarationCount := allDecls.size
    tacticCount      := allTactics.size
    errorCount       := errorCount
  }
  IO.eprintln s!"[lean-kg] {commandRecords.size} commands, {allDecls.size} decls, {allTactics.size} tactics"
  let sv := exMeta.schemaVersion
  let sf := args.sourceFile
  let mn := exMeta.moduleName
  if args.format == "jsonl" then
    let outLines : Array String :=
      #[recordLine sv sf mn "metadata" (toJson exMeta)]
      ++ commandRecords.map (fun c => recordLine sv sf mn "command" (toJson c))
      --++ allDecls.map (fun d => recordLine sv sf mn "declaration" (toJson d))
      --++ allTactics.map (fun t => recordLine sv sf mn "tactic" (toJson t))
      ++ #[recordLine sv sf mn "file_summary" (toJson summary)]
    writeOutput ("\n".intercalate outLines.toList) args.outputFile?
  else
    let obj := fieldsToJson [
      ("metadata",     toJson exMeta),
      ("commands",     toJson commandRecords),
      --("declarations", toJson allDecls),
      --("tactics",      toJson allTactics),
      --("messages",     toJson allMessages),
      ("summary",      toJson summary)
    ]
    writeOutput obj.compress args.outputFile?

private def processSnaps
    (srcCtx  : SourceContext)
    (config  : FrontendConfig)
    (args    : ExtractArgs)
    (exMeta    : ExtractionMetadata)
    : IO UInt32 := do
  let snapsExcept ← try
      Except.ok <$> processFile srcCtx config
    catch e =>
      pure (Except.error e)
  match snapsExcept with
  | .error e =>
    IO.eprintln s!"lean-kg: failed to process file: {e}"
    return 2
  | .ok snaps =>
    let mut commandRecords : Array CommandRecord := #[]
    let mut declCounter := 0
    let doProfile ← profileEnabled
    profileLog doProfile s!"processFile returned: snaps={snaps.size}"
    for snap in snaps do
      profileLog doProfile s!"extract command {snap.index} start: infoTrees={snap.infoTrees.size}"
      let (cmd, dc) ← extractCommand srcCtx snap declCounter config.includeValues config.includeInternalExprs
      profileLog doProfile s!"extract command {snap.index} done: decls={cmd.declarations.size}, tactics={cmd.tactics.size}, messages={cmd.messages.size}"
      commandRecords := commandRecords.push cmd
      declCounter := dc
    profileLog doProfile "build output start"
    buildOutput args exMeta commandRecords
    profileLog doProfile "build output done"
    let errorCount := (commandRecords.foldl (fun a r => a ++ r.messages) #[]).filter (·.severity == "error") |>.size
    if !args.allowErrors && errorCount > 0 then return 2
    return 0

def runExtractCore
    (args    : ExtractArgs)
    (allArgs : Array String)
    : IO UInt32 := do
  let config : FrontendConfig := {
    projectRoot   := ⟨args.projectRoot⟩
    sourceFile    := ⟨args.sourceFile⟩
    moduleName?   := args.moduleName?
    searchPaths   := args.searchPaths
    allowErrors   := args.allowErrors
    includeValues := args.includeValues
    includeInternalExprs := args.includeInternalExprs
  }
  let toolchainOk ← try
    ensureCompatibleToolchain config
    pure true
  catch e =>
    IO.eprintln s!"lean-kg: {e}"
    pure false
  if !toolchainOk then
    return 1
  let srcCtxOpt ← tryIO (buildSourceContext config.sourceFile)
  match srcCtxOpt with
  | none =>
    IO.eprintln s!"lean-kg: cannot read file: {args.sourceFile}"
    return 1
  | some srcCtx =>
    let exMeta ← collectMetadata config allArgs
    IO.eprintln s!"[lean-kg] Extracting: {args.sourceFile}"
    processSnaps srcCtx config args exMeta

-- ---------------------------------------------------------------------------
-- extract command
-- ---------------------------------------------------------------------------

def runExtract (rawArgs : List String) (allArgs : Array String) : IO UInt32 := do
  if rawArgs.contains "--help" then
    IO.println extractHelpText
    return 0
  match parseExtractArgs rawArgs with
  | .error msg => IO.eprintln s!"lean-kg extract: {msg}"; return 1
  | .ok args => runExtractCore args allArgs

-- ---------------------------------------------------------------------------
-- validate command
-- ---------------------------------------------------------------------------

def runValidate (rawArgs : List String) : IO UInt32 := do
  match rawArgs with
  | [] | ["--help"] => IO.println "Usage: lean-kg validate <file.jsonl>"; return 0
  | [path] =>
    let contentOpt ← tryIO (IO.FS.readFile ⟨path⟩)
    match contentOpt with
    | none => IO.eprintln s!"lean-kg validate: cannot read {path}"; return 1
    | some content =>
      let lines := content.splitOn "\n" |>.toArray
      let result := validateJsonlLines lines
      if result.ok then
        IO.println s!"OK: {path}"; return 0
      else
        for err in result.errors do
          IO.eprintln s!"FAIL: {err.message}"
        return 4
  | _ => IO.eprintln "lean-kg validate: expected exactly one file argument"; return 1

-- ---------------------------------------------------------------------------
-- Entry point
-- ---------------------------------------------------------------------------

def main (args : List String) : IO UInt32 := do
  match args with
  | [] | ["--help"] => IO.println helpText; return 0
  | "extract"  :: rest => runExtract rest args.toArray
  | "validate" :: rest => runValidate rest
  | cmd :: _ => IO.eprintln s!"lean-kg: unknown command '{cmd}'"; return 1

end LeanKg.Cli
