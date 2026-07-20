/-
  LeanKg.Extract.Message - Convert Lean.Message to MessageRecord.

  Lean v4.29.0:
  - `Message.pos : Position` (line/column, 1-indexed line)
  - `Message.endPos : Option Position`
  - `FileMap.ofPosition (fm : FileMap) (pos : Position) : String.Pos.Raw` for byte offset
-/

import LeanKg.Schema.Types
import LeanKg.Frontend.Source
import Lean

namespace LeanKg

open Lean

def severityStr : MessageSeverity → String
  | .error       => "error"
  | .warning     => "warning"
  | .information => "info"

partial def safeMessageDataStr : MessageData → String
  | .ofFormatWithInfos fmt => Format.pretty fmt.fmt
  | .ofGoal _ => "<goal>"
  | .ofWidget _ alt => safeMessageDataStr alt
  | .withContext _ data => safeMessageDataStr data
  | .withNamingContext _ data => safeMessageDataStr data
  | .nest _ data => safeMessageDataStr data
  | .group data => safeMessageDataStr data
  | .compose left right => safeMessageDataStr left ++ safeMessageDataStr right
  | .tagged _ data => safeMessageDataStr data
  | .trace traceData header children =>
    let headerStr := safeMessageDataStr header
    let childStrs := children.toList.map safeMessageDataStr |>.filter (fun s => !s.isEmpty)
    let traceName := traceData.cls.toString
    let tracePrefix := if traceName.isEmpty then "" else s!"[{traceName}] "
    "\n".intercalate ((tracePrefix ++ headerStr) :: childStrs)
  | .ofLazy _ _ => "<lazy message>"
   -- ofOriginatingSyntax is a wrapper around messageData to include the syntax 
  -- the error came from. For now we ignore the syntax
  | .ofOriginatingSyntax _ data => safeMessageDataStr data

def messageToRecord (fm : FileMap) (msg : Message) : IO MessageRecord := do
  let text := safeMessageDataStr msg.data
  let startRaw := fm.ofPosition msg.pos
  let stopRaw  := (msg.endPos.map fm.ofPosition).getD startRaw
  let range? : Option SourceRange := some {
    start := sourcePositionOfRaw fm startRaw
    stop  := sourcePositionOfRaw fm stopRaw
  }
  pure {
    severity := severityStr msg.severity
    range?   := range?
    text     := text
  }

end LeanKg
