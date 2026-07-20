/-
  LeanKg.Frontend.Driver - Command-by-command file processing.

  Feature A migration note:
  - header processing still uses `processHeaderCore` so we can preserve current
    `allowErrors` behavior for import failures.
  - the bespoke command loop has been replaced with Lean's standard
    `Lean.Language.Lean.processCommands` snapshot API.
  - `CommandSnapshot` remains the compatibility boundary consumed by Extract/*.
-/

import LeanKg.Schema.Types
import LeanKg.Frontend.Source
import LeanKg.Frontend.Project
import Lean
import Lean.Elab.Frontend

namespace LeanKg

open Lean Elab

private def messageSeverityStr : MessageSeverity → String
  | .error       => "error"
  | .warning     => "warning"
  | .information => "info"

partial def frontendMessageDataStr : MessageData → String
  | .ofFormatWithInfos fmt => Format.pretty fmt.fmt
  | .ofGoal _ => "<goal>"
  | .ofWidget _ alt => frontendMessageDataStr alt
  | .withContext _ data => frontendMessageDataStr data
  | .withNamingContext _ data => frontendMessageDataStr data
  | .nest _ data => frontendMessageDataStr data
  | .group data => frontendMessageDataStr data
  | .compose left right => frontendMessageDataStr left ++ frontendMessageDataStr right
  | .tagged _ data => frontendMessageDataStr data
  | .trace traceData header children =>
    let headerStr := frontendMessageDataStr header
    let childStrs := children.toList.map frontendMessageDataStr |>.filter (fun s => !s.isEmpty)
    let traceName := traceData.cls.toString
    let tracePrefix := if traceName.isEmpty then "" else s!"[{traceName}] "
    "\n".intercalate ((tracePrefix ++ headerStr) :: childStrs)
  | .ofLazy _ _ => "<lazy message>"
  | .ofOriginatingSyntax _ data => frontendMessageDataStr data

private def formatFrontendMessage (msg : Message) : String :=
  s!"{msg.pos.line}:{msg.pos.column}: {messageSeverityStr msg.severity}: {frontendMessageDataStr msg.data}"

private def profileEnabled : IO Bool := do
  pure ((← IO.getEnv "LEAN_KG_PROFILE").isSome)

private def profileLog (enabled : Bool) (msg : String) : IO Unit := do
  if enabled then
    let ms ← IO.monoMsNow
    IO.eprintln s!"[lean-kg profile {ms}ms] {msg}"

-- ---------------------------------------------------------------------------
-- CommandSnapshot - one per top-level Lean command
-- ---------------------------------------------------------------------------

structure CommandSnapshot where
  index        : Nat
  stx          : Syntax
  envBefore    : Environment
  envAfter     : Environment
  infoTrees    : Array InfoTree
  messages     : Array Message
  range?       : Option SourceRange
  source       : String
  sourceOrigin : String

-- ---------------------------------------------------------------------------
-- Helpers for the standard snapshot API
-- ---------------------------------------------------------------------------

private def loadSetupDynlibs (setup? : Option ModuleSetup) : IO Unit := do
  match setup? with
  | none => pure ()
  | some setup =>
    for dynlib in setup.dynlibs do
      Lean.loadDynlib dynlib

private def combineMessages
    (parsed : Language.Snapshot.Diagnostics)
    (elabDiag : Language.Snapshot.Diagnostics)
    : Array Message :=
  parsed.msgLog.toArray ++ elabDiag.msgLog.toArray

private def infoTreesOf
    (snap : Language.Lean.CommandParsedSnapshot)
    : Array InfoTree :=
  match snap.elabSnap.infoTreeSnap.get.infoTree? with
  | some tree => #[tree]
  | none => #[]

private partial def collectCommandSnapshots
    (srcCtx     : SourceContext)
    (nextIndex  : Nat)
    (envBefore  : Environment)
    (task       : Language.SnapshotTask Language.Lean.CommandParsedSnapshot)
    : IO (Array CommandSnapshot) := do
  let snap := task.get
  if Parser.isTerminalCommand snap.stx then
    pure #[]
  else
    let result := snap.elabSnap.resultSnap.get
    let range? := rangeOfSyntax srcCtx.fileMap snap.stx
    let slice := sourceSliceOf srcCtx snap.stx
    let current : CommandSnapshot := {
      index        := nextIndex
      stx          := snap.stx
      envBefore    := envBefore
      envAfter     := result.cmdState.env
      infoTrees    := infoTreesOf snap
      messages     := combineMessages snap.diagnostics result.diagnostics
      range?       := range?
      source       := slice.text
      sourceOrigin := slice.origin
    }
    let rest ←
      match snap.nextCmdSnap? with
      | none => pure #[]
      | some next => collectCommandSnapshots srcCtx (nextIndex + 1) result.cmdState.env next
    pure (#[current] ++ rest)

-- ---------------------------------------------------------------------------
-- Process a Lean source file command by command
-- ---------------------------------------------------------------------------

def processFile (ctx : SourceContext) (config : FrontendConfig) : IO (Array CommandSnapshot) := do
  let doProfile ← profileEnabled
  profileLog doProfile "initialize search path"
  initializeSearchPath config
  enableImportedInitializers

  let inputCtx := Parser.mkInputContext ctx.source ctx.srcFilePath.toString
  let mainModule := (moduleNameForConfig config).toName

  -- Process header: parses imports and loads extensions/syntax
  let (header, parserState0, headerMessages) ← Parser.parseHeader inputCtx
  let headerInfo := Elab.HeaderSyntax.toModuleHeader header
  let setup ← loadLakeSetup config headerInfo
  loadSetupDynlibs (some setup)
  let opts := setup.options.toOptions
  let imports := setup.imports?.getD headerInfo.imports
  let isModule := setup.isModule || headerInfo.isModule
  let plugins := setup.plugins
  let package? := setup.package?
  let importArts := setup.importArts
  profileLog doProfile s!"process header: imports={imports.size}, lake setup loaded"
  let (env0, messages0) ← Elab.processHeaderCore (Elab.HeaderSyntax.startPos header) imports isModule
    opts headerMessages inputCtx (plugins := plugins) (leakEnv := true)
    (mainModule := mainModule) (package? := package?) (arts := importArts)
  profileLog doProfile s!"processed header: messages={messages0.toList.length}"

  let headerErrors := messages0.toList.filter (fun m => m.severity == .error)
  if !config.allowErrors && !headerErrors.isEmpty then
    let details := "\n".intercalate (headerErrors.map formatFrontendMessage)
    throw (IO.userError s!"Import errors ({headerErrors.length}) in {ctx.srcFilePath}:\n{details}")

  -- Initial command state
  let cmdState := Command.mkState env0 messages0 opts
  let mut snapshots : Array CommandSnapshot := #[]
  let mut nextIndex := 0

  -- If the header produced messages (import errors, warnings), surface them
  -- as a synthetic snapshot so callers can see them.
  if !messages0.toList.isEmpty then
    let headerSnap : CommandSnapshot := {
      index        := nextIndex
      stx          := header
      envBefore    := env0
      envAfter     := env0
      infoTrees    := #[]
      messages     := messages0.toArray
      range?       := none
      source       := ""
      sourceOrigin := "header"
    }
    snapshots := snapshots.push headerSnap
    nextIndex := nextIndex + 1

  profileLog doProfile "process commands with standard frontend"
  let firstCmdTask ← Language.Lean.processCommands inputCtx parserState0 cmdState
  let cmdSnapshots ← collectCommandSnapshots ctx nextIndex cmdState.env {
    stx? := none
    task := firstCmdTask
    cancelTk? := none
  }
  snapshots := snapshots ++ cmdSnapshots

  pure snapshots

end LeanKg
