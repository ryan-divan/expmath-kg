/-
  LeanKg.Schema.Validate - Record-level schema validation.
-/

import LeanKg.Schema.Types
import Lean.Data.Json

namespace LeanKg

open Lean

structure ValidationError where
  message : String
  record? : Option String
  deriving Repr

structure ValidationResult where
  ok     : Bool
  errors : Array ValidationError
  deriving Repr

def ValidationResult.empty : ValidationResult := { ok := true, errors := #[] }

def ValidationResult.addError (r : ValidationResult) (msg : String) (rec? : Option String := none) : ValidationResult :=
  { ok := false, errors := r.errors.push { message := msg, record? := rec? } }

-- ---------------------------------------------------------------------------
-- JSONL-level validation
-- ---------------------------------------------------------------------------

private def requiredString (obj : Json) (key : String) : Option String :=
  match obj.getObjVal? key with
  | .ok (.str s) => some s
  | _            => none

private def exceptIsError {α β : Type} : Except α β → Bool
  | .error _ => true
  | _        => false

private def trimLine (s : String) : String :=
  -- Manual trim for v4.29.0 compatibility
  let chars := s.toList
  let trimFront := chars.dropWhile Char.isWhitespace
  let trimBack := trimFront.reverse.dropWhile Char.isWhitespace |>.reverse
  String.ofList trimBack

def validateJsonlLines (lines : Array String) : ValidationResult :=
  Id.run do
    let mut result := ValidationResult.empty
    let mut seenIds : Array String := #[]
    let mut knownCommandIds : Array String := #[]

    -- First pass: required fields and id tracking
    for i in List.range lines.size do
      let line := lines[i]!
      let lineNum := i + 1
      if (trimLine line).isEmpty then continue
      match Json.parse line with
      | .error e =>
        result := result.addError s!"Line {lineNum}: invalid JSON: {e}"
      | .ok json =>
        for key in (["schema_version", "record", "source_file", "module"] : List String) do
          if exceptIsError (json.getObjVal? key) then
            result := result.addError s!"Line {lineNum}: missing required field '{key}'"

        if let .ok (.str kind) := json.getObjVal? "record" then
          if kind == "command" then
            if let some cid := requiredString json "id" then
              if seenIds.contains cid then
                result := result.addError s!"Line {lineNum}: duplicate id '{cid}'"
              else
                seenIds := seenIds.push cid
                knownCommandIds := knownCommandIds.push cid

          if kind == "tactic" || kind == "declaration" then
            if let some tid := requiredString json "id" then
              if seenIds.contains tid then
                result := result.addError s!"Line {lineNum}: duplicate id '{tid}'"
              else
                seenIds := seenIds.push tid

    -- Second pass: cross-reference checks
    for i in List.range lines.size do
      let line := lines[i]!
      let lineNum := i + 1
      if (trimLine line).isEmpty then continue
      if let .ok json := Json.parse line then
        if let .ok (.str kind) := json.getObjVal? "record" then
          if kind == "tactic" || kind == "declaration" then
            match requiredString json "command_id" with
            | none =>
              result := result.addError s!"Line {lineNum}: missing required field 'command_id'"
            | some cid =>
              if !knownCommandIds.contains cid then
                result := result.addError s!"Line {lineNum}: command_id '{cid}' not found in output"

    result

end LeanKg
