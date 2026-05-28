/-
  LeanKg.Frontend.Project - Project root resolution, toolchain, search paths,
  and Lean frontend initialization.

  Lean v4.29.0 API notes:
  - `Lean.initSearchPath (sysroot : System.FilePath) : IO Unit` - mutates global
  - `Lean.searchPathRef : IO.Ref SearchPath` - for reading/setting
  - `System.FilePath` is the correct path type (field names must not shadow it)
  - `Lean.Elab.processHeader` signature:
      processHeader (header : HeaderSyntax) (opts : Options) (messages : MessageLog)
        (inputCtx : Parser.InputContext) (trustLevel : UInt32 := 0)
        (plugins : Array System.FilePath := #[]) (leakEnv : Bool := false)
        (mainModule : Name := Name.anonymous) : IO (Environment × MessageLog)
-/

import LeanKg.Schema.Types
import Lean

namespace LeanKg

open Lean

@[extern "lean_enable_initializer_execution"]
private opaque enableInitializerExecution : IO Unit

-- ---------------------------------------------------------------------------
-- Configuration
-- ---------------------------------------------------------------------------

structure FrontendConfig where
  projectRoot   : System.FilePath
  sourceFile    : System.FilePath
  moduleName?   : Option String
  searchPaths   : List String
  allowErrors   : Bool
  includeValues : Bool
  includeInternalExprs : Bool := false
  deriving Repr

-- ---------------------------------------------------------------------------
-- Toolchain
-- ---------------------------------------------------------------------------

def resolveToolchain (root : System.FilePath) : IO String := do
  let path := root / "lean-toolchain"
  if ← System.FilePath.pathExists path then
    let s ← IO.FS.readFile path
    -- Manual trim: drop leading/trailing whitespace
    let chars := s.toList
    let front := chars.dropWhile Char.isWhitespace
    let back := front.reverse.dropWhile Char.isWhitespace |>.reverse
    pure (String.ofList back)
  else
    pure Lean.versionString

-- ---------------------------------------------------------------------------
-- Module name derivation
-- ---------------------------------------------------------------------------

private def stripPre (s pre : String) : String :=
  if s.startsWith pre then (s.drop pre.length).toString else s

private def dropExtension (s : String) : String :=
  match s.splitOn "." |>.reverse with
  | _ :: rest => ".".intercalate rest.reverse
  | [] => s

def moduleNameForConfig (config : FrontendConfig) : String :=
  match config.moduleName? with
  | some m => m
  | none =>
    let rootStr := config.projectRoot.toString
    let fileStr := config.sourceFile.toString
    let relPath := stripPre (stripPre fileStr rootStr) "/"
    dropExtension (relPath.replace "/" ".")

def moduleSetupPathForConfig (config : FrontendConfig) : System.FilePath :=
  config.projectRoot / ".lake" / "build" / "ir" /
    ((moduleNameForConfig config).replace "." "/" ++ ".setup.json")

def loadModuleSetup? (config : FrontendConfig) : IO (Option ModuleSetup) := do
  let path := moduleSetupPathForConfig config
  if ← path.pathExists then
    some <$> ModuleSetup.load path
  else
    pure none

def enableImportedInitializers : IO Unit :=
  enableInitializerExecution

-- ---------------------------------------------------------------------------
-- Search path initialization
-- ---------------------------------------------------------------------------

def initializeSearchPath (config : FrontendConfig) : IO Unit := do
  let sysroot ← Lean.findSysroot
  Lean.initSearchPath sysroot
  -- Automatically add the project's lake build output directory so that
  -- `import` statements in the target file can resolve project oleans.
  let lakeLib := config.projectRoot / ".lake" / "build" / "lib" / "lean"
  let sp ← Lean.searchPathRef.get
  let auto : SearchPath :=
    if ← lakeLib.pathExists then [lakeLib] else []
  -- Also add any package build dirs under .lake/packages/
  let pkgRoot := config.projectRoot / ".lake" / "packages"
  let pkgPaths : SearchPath ← do
    if ← pkgRoot.pathExists then do
      let entries ← pkgRoot.readDir
      let mut paths : SearchPath := []
      for e in entries do
        let p := e.path / ".lake" / "build" / "lib" / "lean"
        if ← p.pathExists then paths := paths ++ [p]
      pure paths
    else pure []
  -- Extra paths from CLI --search-path flags
  let extras : SearchPath := config.searchPaths.map System.FilePath.mk
  Lean.searchPathRef.set (sp ++ auto ++ pkgPaths ++ extras)

-- ---------------------------------------------------------------------------
-- Header processing
-- ---------------------------------------------------------------------------

def processFileHeader
    (source   : String)
    (filePath : System.FilePath)
    : IO (Environment × MessageLog) := do
  let inputCtx := Parser.mkInputContext source filePath.toString
  let (header, _parserState, messages) ← Parser.parseHeader inputCtx
  let (env, messages) ← Elab.processHeader header {} messages inputCtx
  pure (env, messages)

end LeanKg
