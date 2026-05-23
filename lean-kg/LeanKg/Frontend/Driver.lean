/-
  LeanKg.Frontend.Driver — Command-by-command file processing.

  Interim implementation: processes all commands via per-command elaboration.
  The interface is designed for replacement with Lean.Language.Lean.process
  snapshot API if needed.

  Lean v4.29.0 API notes:
  - `Parser.parseHeader (inputCtx) : IO (header × ModuleParserState × MessageLog)`
  - `Parser.ParserModuleContext.mk (env : Environment) (opts : Options) (mainModule : Name)
       (openDecls : List OpenDecl) : ParserModuleContext`
  - `Parser.ModuleParserState.mk (pos : String.Pos.Raw) (done : Bool) : ModuleParserState`
  - `Parser.parseCommand (inputCtx) (pCtx) (ps) (messages) : Syntax × ModuleParserState × MessageLog`
  - `Command.CommandElabM = ReaderT Context (StateRefT' IO.RealWorld State (EIO Exception))`
  - To run: `IO.mkRef cmdState` then `m.run cmdCtx ref` (returns EIO Exception)
  - `Command.Context` fields: `fileName`, `fileMap`, `snap?`, `cancelTk?`
  - EOF sentinel: `stx.isOfKind \`Lean.Parser.Command.eoi` (NOT Module.eoi)
  - `Command.State.infoState.trees : PersistentArray InfoTree`
  - `PersistentArray.toArray : PersistentArray α → Array α`
-/

import LeanKg.Schema.Types
import LeanKg.Frontend.Source
import LeanKg.Frontend.Project
import LeanKg.Frontend.MacroFallbacks
import LeanKg.Frontend.TacticFallbacks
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

private def formatFrontendMessage (msg : Message) : String :=
  s!"{msg.pos.line}:{msg.pos.column}: {messageSeverityStr msg.severity}: {frontendMessageDataStr msg.data}"

private def profileEnabled : IO Bool := do
  pure ((← IO.getEnv "LEAN_KG_PROFILE").isSome)

private def profileLog (enabled : Bool) (msg : String) : IO Unit := do
  if enabled then
    let ms ← IO.monoMsNow
    IO.eprintln s!"[lean-kg profile {ms}ms] {msg}"

-- ---------------------------------------------------------------------------
-- CommandSnapshot — one per top-level Lean command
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
-- Run a CommandElabM action in IO
-- Returns the new state (errors end up in message log, not as exceptions,
-- because Command.elabCommand catches elaboration errors internally)
-- ---------------------------------------------------------------------------

private def runCommandElabM
    (ctx : Command.Context)
    (s   : Command.State)
    (m   : Command.CommandElabM Unit)
    : IO Command.State := do
  let s_ref ← IO.mkRef s
  let result ← (m.run ctx s_ref).toBaseIO
  match result with
  | .error _ => pure ()   -- errors are captured in message log
  | .ok _    => pure ()
  s_ref.get

-- ---------------------------------------------------------------------------
-- Process a Lean source file command by command
-- ---------------------------------------------------------------------------

def processFile (ctx : SourceContext) (config : FrontendConfig) : IO (Array CommandSnapshot) := do
  let doProfile ← profileEnabled
  -- Set up search paths
  profileLog doProfile "initialize search path"
  initializeSearchPath config
  enableImportedInitializers

  let inputCtx := Parser.mkInputContext ctx.source ctx.srcFilePath.toString
  let mainModule := (moduleNameForConfig config).toName

  -- Process header: parses imports and loads extensions/syntax
  let (header, parserState0, headerMessages) ← Parser.parseHeader inputCtx
  let headerInfo := Elab.HeaderSyntax.toModuleHeader header
  let setup? ← loadModuleSetup? config
  let opts := setup?.map (·.options.toOptions) |>.getD {}
  let imports := setup?.bind (·.imports?) |>.getD headerInfo.imports
  let isModule := setup?.map (fun s => s.isModule || headerInfo.isModule) |>.getD headerInfo.isModule
  let plugins := setup?.map (·.plugins) |>.getD #[]
  let package? := setup?.bind (·.package?)
  let importArts := setup?.map (·.importArts) |>.getD {}
  profileLog doProfile s!"process header: imports={imports.size}, setup={setup?.isSome}"
  let (env0, messages0) ← Elab.processHeaderCore (Elab.HeaderSyntax.startPos header) imports isModule
    opts headerMessages inputCtx (plugins := plugins) (leakEnv := true)
    (mainModule := mainModule) (package? := package?) (arts := importArts)
  profileLog doProfile s!"processed header: messages={messages0.toList.length}"

  let headerErrors := messages0.toList.filter (fun m => m.severity == .error)
  if !config.allowErrors && !headerErrors.isEmpty then
    let details := "\n".intercalate (headerErrors.map formatFrontendMessage)
    throw (IO.userError s!"Import errors ({headerErrors.length}) in {ctx.srcFilePath}:\n{details}")

  -- Initial command state
  let mut cmdState := Command.mkState env0 messages0 opts
  let mut ps := parserState0
  let mut snapshots : Array CommandSnapshot := #[]
  let mut idx := 0

  -- If the header produced messages (import errors, warnings), surface them
  -- as a synthetic snapshot so callers can see them.
  if !messages0.toList.isEmpty then
    let headerSnap : CommandSnapshot := {
      index        := idx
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
    idx := idx + 1

  -- Elaborate commands one at a time
  -- Use elabCommandTopLevel (the official frontend entry point) which sets up
  -- withInitQuotContext so that macro expansion has a valid quotation context.
  repeat do
    let envBefore := cmdState.env

    -- Build parser context from the current scope (picks up open declarations)
    let scope := cmdState.scopes.head!
    let pCtx : Parser.ParserModuleContext := {
      env           := cmdState.env
      options       := scope.opts
      currNamespace := scope.currNamespace
      openDecls     := scope.openDecls
    }

    -- Parse next command; parser appends to the existing accumulated messages
    let (stx, newPs, parsedMsgs) := Parser.parseCommand inputCtx pCtx ps cmdState.messages

    -- EOF check
    if stx.isOfKind `Lean.Parser.Command.eoi then break
    let range? := rangeOfSyntax ctx.fileMap stx
    let loc :=
      match range? with
      | some r => s!"{r.start.line}:{r.start.column}"
      | none => "?:?"
    profileLog doProfile s!"command {idx} start {loc} {stx.getKind}"

    let cmdCtx : Command.Context := {
      fileName  := inputCtx.fileName
      fileMap   := inputCtx.fileMap
      snap?     := none
      cancelTk? := none
    }

    -- elabCommandTopLevel resets messages and infoState internally, then adds
    -- messages/trees from this command.  Pass parsedMsgs as the base so that
    -- the reset lands cleanly; we collect the per-command result afterwards.
    let cmdStateWithParse := { cmdState with messages := parsedMsgs }
    let cmdStateAfter ← runCommandElabM cmdCtx cmdStateWithParse (Command.elabCommandTopLevel stx)
    profileLog doProfile s!"command {idx} elaborated: messages={cmdStateAfter.messages.toList.length}, infoTrees={cmdStateAfter.infoState.trees.size}"

    -- After elabCommandTopLevel, .messages = messages from this command only
    let newMsgs := cmdStateAfter.messages.toArray
    let trees   := cmdStateAfter.infoState.trees.toArray

    let slice  := sourceSliceOf ctx stx
    let snap : CommandSnapshot := {
      index        := idx
      stx          := stx
      envBefore    := envBefore
      envAfter     := cmdStateAfter.env
      infoTrees    := trees
      messages     := newMsgs
      range?       := range?
      source       := slice.text
      sourceOrigin := slice.origin
    }
    snapshots := snapshots.push snap
    profileLog doProfile s!"command {idx} snap stored"

    -- Advance: carry forward accumulated messages (parsedMsgs already includes
    -- messages from all prior commands) + this command's elab messages.
    ps := newPs
    cmdState := { cmdStateAfter with
      messages  := parsedMsgs.append cmdStateAfter.messages
      infoState := {}
    }
    idx := idx + 1

  pure snapshots

end LeanKg
