/-
  LeanKg.Frontend.Project - Project root resolution, toolchain, search paths,
  and Lean frontend initialization.

  Feature A migration note:
  - file setup now comes from `lake setup-file <file> - --no-build --no-cache`
    so we use Lake's built-project view of the file instead of ad hoc
    `.setup.json` lookup.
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

private def trimAscii (s : String) : String :=
  let chars := s.toList
  let front := chars.dropWhile Char.isWhitespace
  let back := front.reverse.dropWhile Char.isWhitespace |>.reverse
  String.ofList back

private def noLakefileMessage (config : FrontendConfig) : String :=
  s!"No Lake project found for {config.sourceFile}. Run the extractor from a built Lake project root."

private def staleBuildMessage (config : FrontendConfig) : String :=
  s!"Lake reported out-of-date or missing build artifacts for {config.sourceFile}. Run `lake build` in {config.projectRoot} and try again."

private def setupFailureMessage
    (config : FrontendConfig)
    (stdout stderr : String)
    : String :=
  let parts := [stderr, stdout].filter (fun s => !(trimAscii s).isEmpty)
  let details := String.intercalate "\n" parts
  if details.isEmpty then
    s!"`lake setup-file` failed for {config.sourceFile}."
  else
    s!"`lake setup-file` failed for {config.sourceFile}:\n{details}"

def loadLakeSetup (config : FrontendConfig) (header : ModuleHeader) : IO ModuleSetup := do
  let spawnArgs : IO.Process.SpawnArgs := {
    cmd := "lake"
    args := #["setup-file", config.sourceFile.toString, "-", "--no-build", "--no-cache"]
    cwd := config.projectRoot
    stdin := .piped
    stdout := .piped
    stderr := .piped
  }
  let child ← IO.Process.spawn spawnArgs
  let (stdin, child) ← child.takeStdin
  stdin.putStrLn (toJson header).compress
  stdin.flush
  let stderrTask ← IO.asTask child.stderr.readToEnd Task.Priority.dedicated
  let stdout := trimAscii (← child.stdout.readToEnd)
  let stderr := trimAscii (← IO.ofExcept stderrTask.get)
  let exitCode ← child.wait
  match exitCode with
  | 0 =>
    match Json.parse stdout >>= fromJson? with
    | .ok setup => pure setup
    | .error msg =>
      throw <| IO.userError s!"Invalid `lake setup-file` output for {config.sourceFile}: {msg}\n{stdout}"
  | 2 => throw <| IO.userError (noLakefileMessage config)
  | 3 => throw <| IO.userError (staleBuildMessage config)
  | _ => throw <| IO.userError (setupFailureMessage config stdout stderr)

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

end LeanKg
