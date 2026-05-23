/-
  LeanKg.Extract.Metadata — Collect ExtractionMetadata.

  Lean v4.29.0:
  - Use `System.FilePath` throughout (not bare `FilePath`)
  - No `String.trim`, `String.stripPrefix`, `String.dropRight` — use alternatives
  - `System.FilePath.pathExists : System.FilePath → IO Bool`
-/

import LeanKg.Schema.Types
import LeanKg.Frontend.Project
import Lean

namespace LeanKg

open Lean

def schemaVersion : String := "1.0.0"
def extractorVersion : String := "0.1.0"

private def trimStr (s : String) : String :=
  let front := s.toList.dropWhile Char.isWhitespace
  let back := front.reverse.dropWhile Char.isWhitespace |>.reverse
  String.ofList back

def gitCommit (root : System.FilePath) : IO (Option String) := do
  try
    let out ← IO.Process.output {
      cmd  := "git"
      args := #["rev-parse", "--short", "HEAD"]
      cwd  := some root.toString
    }
    if out.exitCode == 0 then pure (some (trimStr out.stdout))
    else pure none
  catch _ => pure none

def lakeManifestHash (root : System.FilePath) : IO (Option String) := do
  let path := root / "lake-manifest.json"
  try
    if ← System.FilePath.pathExists path then
      let content ← IO.FS.readFile path
      let fingerprint := s!"{content.length}:{content.take 32}"
      pure (some fingerprint)
    else pure none
  catch _ => pure none

def collectMetadata
    (config  : FrontendConfig)
    (cliArgs : Array String)
    : IO ExtractionMetadata := do
  let toolchain ← resolveToolchain config.projectRoot
  let commit?   ← gitCommit config.projectRoot
  let manifest? ← lakeManifestHash config.projectRoot
  let now ← IO.monoMsNow
  let timestamp := s!"epoch-ms:{now}"
  -- Compute relative path
  let rootStr := config.projectRoot.toString
  let fileStr := config.sourceFile.toString
  let relPath := if fileStr.startsWith rootStr then (fileStr.drop rootStr.length).toString else fileStr
  let relPath := if relPath.startsWith "/" then (relPath.drop 1).toString else relPath
  pure {
    schemaVersion      := schemaVersion
    extractorVersion   := extractorVersion
    leanVersion        := Lean.versionString
    toolchain          := toolchain
    projectRoot        := rootStr
    sourceFile         := fileStr
    sourceFileRelative := relPath
    moduleName         := moduleNameForConfig config
    lakeManifestHash?  := manifest?
    projectGitCommit?  := commit?
    packages           := #[]
    extractedAt        := timestamp
    cliArgs            := cliArgs
  }

end LeanKg
