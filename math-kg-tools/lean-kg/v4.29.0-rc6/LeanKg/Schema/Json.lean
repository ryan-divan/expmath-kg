/-
  LeanKg.Schema.Json - ToJson instances for all schema types.
-/

import LeanKg.Schema.Types
import Lean.Data.Json

namespace LeanKg

open Lean

-- ---------------------------------------------------------------------------
-- Helpers
-- ---------------------------------------------------------------------------

-- Build a Json object field list, accepting only Json values.
-- Use `jstr` to wrap string literals so list element types stay uniform.
private abbrev Fields := List (String × Json)

private def jstr (s : String) : Json := .str s
private def jnat (n : Nat)    : Json := .num n
private def jbool (b : Bool)  : Json := .bool b

private def optField (k : String) (v : Option Json) : Fields :=
  match v with
  | none   => []
  | some j => [(k, j)]

def fieldsToJson (fs : Fields) : Json := Json.mkObj fs

-- ---------------------------------------------------------------------------
-- SourcePosition / SourceRange
-- ---------------------------------------------------------------------------

instance : ToJson SourcePosition where
  toJson p : Json := fieldsToJson [
    ("line",        jnat p.line),
    ("column",      jnat p.column),
    ("byte_offset", jnat p.byteOffset)
  ]

instance : ToJson SourceRange where
  toJson r : Json := fieldsToJson [
    ("start", toJson r.start),
    ("stop",  toJson r.stop)
  ]

-- ---------------------------------------------------------------------------
-- LevelRecord
-- ---------------------------------------------------------------------------

partial def levelToJson : LevelRecord → Json
  | .zero         => fieldsToJson [("type", jstr "zero")]
  | .succ l       => fieldsToJson [("type", jstr "succ"), ("level", levelToJson l)]
  | .max a b      => fieldsToJson [("type", jstr "max"), ("left", levelToJson a), ("right", levelToJson b)]
  | .imax a b     => fieldsToJson [("type", jstr "imax"), ("left", levelToJson a), ("right", levelToJson b)]
  | .param n      => fieldsToJson [("type", jstr "param"), ("name", jstr n)]
  | .mvar n       => fieldsToJson [("type", jstr "mvar"), ("name", jstr n)]
  | .truncated d  => fieldsToJson [("type", jstr "truncated"), ("reason", jstr "max_level_depth"), ("depth", jnat d)]

instance : ToJson LevelRecord where toJson := levelToJson

-- ---------------------------------------------------------------------------
-- ExprRecord
-- ---------------------------------------------------------------------------

partial def exprToJson : ExprRecord → Json
  | .bvar idx      => fieldsToJson [("type", jstr "bvar"), ("idx", jnat idx)]
  | .fvar id       => fieldsToJson [("type", jstr "fvar"), ("id", jstr id)]
  | .mvar id       => fieldsToJson [("type", jstr "mvar"), ("id", jstr id)]
  | .sort l        => fieldsToJson [("type", jstr "sort"), ("level", levelToJson l)]
  | .const n ls    => fieldsToJson [("type", jstr "const"), ("name", jstr n),
                        ("levels", .arr (ls.map levelToJson))]
  | .app fn arg    => fieldsToJson [("type", jstr "app"), ("fn", exprToJson fn), ("arg", exprToJson arg)]
  | .lam bn bi d b => fieldsToJson [("type", jstr "lam"), ("binder_name", jstr bn), ("binder_info", jstr bi),
                        ("domain", exprToJson d), ("body", exprToJson b)]
  | .forall_ bn bi d b => fieldsToJson [("type", jstr "forall"), ("binder_name", jstr bn), ("binder_info", jstr bi),
                        ("domain", exprToJson d), ("body", exprToJson b)]
  | .letE n t v b  => fieldsToJson [("type", jstr "let"), ("name", jstr n),
                        ("decl_type", exprToJson t), ("value", exprToJson v), ("body", exprToJson b)]
  | .litNat n      => fieldsToJson [("type", jstr "lit_nat"), ("value", jnat n)]
  | .litStr s      => fieldsToJson [("type", jstr "lit_str"), ("value", jstr s)]
  | .mdata k e     => fieldsToJson [("type", jstr "mdata"), ("key", jstr k), ("expr", exprToJson e)]
  | .proj tn i e   => fieldsToJson [("type", jstr "proj"), ("type_name", jstr tn), ("idx", jnat i), ("expr", exprToJson e)]
  | .truncated d   => fieldsToJson [("type", jstr "truncated"), ("reason", jstr "max_expr_depth"), ("depth", jnat d)]

instance : ToJson ExprRecord where toJson := exprToJson

-- ---------------------------------------------------------------------------
-- SurfaceExprRecord
-- ---------------------------------------------------------------------------

partial def surfaceExprToJson : SurfaceExprRecord → Json
  | .ident n      => fieldsToJson [("type", jstr "ident"), ("name", jstr n)]
  | .global_ n m? =>
    fieldsToJson ([("type", jstr "global"), ("name", jstr n)] ++ optField "module" (m?.map jstr))
  | .sort n       => fieldsToJson [("type", jstr "sort"), ("name", jstr n)]
  | .litNat n     => fieldsToJson [("type", jstr "lit_nat"), ("value", jnat n)]
  | .litStr s     => fieldsToJson [("type", jstr "lit_str"), ("value", jstr s)]
  | .app fn args  => fieldsToJson [("type", jstr "app"), ("fn", surfaceExprToJson fn),
                         ("args", .arr (args.map surfaceExprToJson))]
  | .op op args   => fieldsToJson [("type", jstr "op"), ("op", jstr op),
                         ("args", .arr (args.map surfaceExprToJson))]
  | .binder k n bi d b => fieldsToJson [
      ("type", jstr "binder"), ("kind", jstr k), ("name", jstr n),
      ("binder_info", jstr bi), ("domain", surfaceExprToJson d), ("body", surfaceExprToJson b)
    ]
  | .letE n t v b => fieldsToJson [("type", jstr "let"), ("name", jstr n),
                         ("decl_type", surfaceExprToJson t), ("value", surfaceExprToJson v),
                         ("body", surfaceExprToJson b)]
  | .proj tn i e  => fieldsToJson [("type", jstr "proj"), ("type_name", jstr tn),
                         ("idx", jnat i), ("expr", surfaceExprToJson e)]
  | .mvar n       => fieldsToJson [("type", jstr "mvar"), ("name", jstr n)]
  | .bvar idx     => fieldsToJson [("type", jstr "bvar"), ("idx", jnat idx)]
  | .truncated d  => fieldsToJson [("type", jstr "truncated"), ("reason", jstr "max_surface_expr_depth"), ("depth", jnat d)]

instance : ToJson SurfaceExprRecord where toJson := surfaceExprToJson

-- ---------------------------------------------------------------------------
-- SyntaxRecord
-- ---------------------------------------------------------------------------

partial def syntaxRecordToJson : SyntaxRecord → Json
  | .node k r cs    =>
    let base : Fields := [("tag", jstr "node"), ("kind", jstr k),
                          ("children", .arr (cs.map syntaxRecordToJson))]
    fieldsToJson (base ++ optField "range" (r.map toJson))
  | .atom v r        =>
    let base : Fields := [("tag", jstr "atom"), ("value", jstr v)]
    fieldsToJson (base ++ optField "range" (r.map toJson))
  | .ident raw val r =>
    let base : Fields := [("tag", jstr "ident"), ("raw", jstr raw), ("value", jstr val)]
    fieldsToJson (base ++ optField "range" (r.map toJson))
  | .missing         => fieldsToJson [("tag", jstr "missing")]
  | .truncated d     => fieldsToJson [("tag", jstr "truncated"), ("reason", jstr "max_syntax_depth"), ("depth", jnat d)]

instance : ToJson SyntaxRecord where toJson := syntaxRecordToJson

-- ---------------------------------------------------------------------------
-- HypothesisRecord
-- ---------------------------------------------------------------------------

instance : ToJson HypothesisRecord where
  toJson h : Json :=
    let base : Fields := [
      ("fvar_id",                   jstr h.fvarId),
      ("user_name",                 jstr h.userName),
      ("binder_info",               jstr h.binderInfo),
      ("kind",                      jstr h.kind),
      ("is_implementation_detail",  jbool h.isImplementationDetail),
      ("type_pretty",               jstr h.typePretty)
    ]
    fieldsToJson (base
      ++ optField "type_syntax"  (h.typeSyntax?.map toJson)
      ++ optField "type_expr"    (h.typeExpr?.map toJson)
      ++ optField "value_pretty" (h.valuePretty?.map jstr)
      ++ optField "value_syntax" (h.valueSyntax?.map toJson)
      ++ optField "value_expr"   (h.valueExpr?.map toJson))

-- ---------------------------------------------------------------------------
-- GoalRecord
-- ---------------------------------------------------------------------------

instance : ToJson GoalRecord where
  toJson g : Json :=
    let base : Fields := [
      ("mvar_id",       jstr g.mvarId),
      ("target_pretty", jstr g.targetPretty),
      ("hypotheses",    toJson g.hypotheses)
    ]
    fieldsToJson (base
      ++ optField "target_syntax" (g.targetSyntax?.map toJson)
      ++ optField "target_expr" (g.targetExpr?.map toJson)
      ++ optField "tag" (g.tag?.map jstr))

-- ---------------------------------------------------------------------------
-- MessageRecord
-- ---------------------------------------------------------------------------

instance : ToJson MessageRecord where
  toJson m : Json :=
    let base : Fields := [
      ("severity", jstr m.severity),
      ("text",     jstr m.text)
    ]
    fieldsToJson (base ++ optField "range" (m.range?.map toJson))

-- ---------------------------------------------------------------------------
-- TacticRecord
-- ---------------------------------------------------------------------------

instance : ToJson TacticRecord where
  toJson t : Json :=
    let base : Fields := [
      ("id",               jstr t.id),
      ("command_id",       jstr t.commandId),
      ("depth",            jnat t.depth),
      ("sibling_index",    jnat t.siblingIndex),
      ("sibling_count",    jnat t.siblingCount),
      ("index_in_command", jnat t.indexInCommand),
      ("role",             jstr t.role),
      --("source",           jstr t.source),
      --("source_origin",    jstr t.sourceOrigin),
      ("syntax_kind",      jstr t.syntaxKind),
      ("elaborator",       jstr t.elaborator),
      ("elaboration_matched", jbool t.elaborationMatched),
      ("is_user_facing",   jbool t.isUserFacing),
      ("is_wrapper",       jbool t.isWrapper),
      ("child_ids",        toJson t.childIds),
      --("goals_before",     toJson t.goalsBefore),
      ("goals_after",      toJson t.goalsAfter),
      ("syntaxRec",        toJson t.syntaxRec),
    ]
    fieldsToJson (base
      ++ optField "declaration_name" (t.declarationName?.map jstr)
      ++ optField "parent_id"        (t.parentId?.map jstr)
      ++ optField "prev_sibling_id"  (t.prevSiblingId?.map jstr)
      ++ optField "next_sibling_id"  (t.nextSiblingId?.map jstr)
      ++ optField "branch_label"     (t.branchLabel?.map jstr)
      --     ++ optField "reprint"          (t.reprint?.map jstr)
      ++ optField "goals_before"     (t.goalsBefore?.map toJson)
      ++ optField "range"            (t.range?.map toJson))

-- ---------------------------------------------------------------------------
-- DeclarationRecord
-- ---------------------------------------------------------------------------

instance : ToJson ReferenceRecord where
  toJson r : Json :=
    let base : Fields := [("name", jstr r.name)]
    fieldsToJson (base ++ optField "module" (r.module?.map jstr))

instance : ToJson DeclarationRecord where
  toJson d : Json :=
    let base : Fields := [
      ("id",           jstr d.id),
      ("name",         jstr d.name),
      ("command_id",   jstr d.commandId),
      ("kind",         jstr d.kind),
      ("is_generated", jbool d.isGenerated),
      ("attributes",   toJson d.attributes),
      -- ("type_pretty",  jstr d.typePretty),   -- superseded by typeFull
      ("typeFull", jstr d.typeFull),
      ("level_params", toJson d.levelParams),
      ("dependencies", toJson d.dependencies),
      ("dependency_refs", toJson d.dependencyRefs),
      ("proof_dependencies", toJson d.proofDependencies),
      ("proof_dependency_refs", toJson d.proofDependencyRefs)
    ]
    fieldsToJson (base
      ++ optField "range"        (d.range?.map toJson)
      ++ optField "source"       (d.source?.map jstr)
      ++ optField "statement"    (d.statementSource?.map jstr)
      ++ optField "proof"        (d.proofSource?.map jstr)
      ++ optField "doc_string"   (d.docString?.map jstr)
      ++ optField "parent_name"  (d.parentName?.map jstr)
      -- ++ optField "type_syntax"  (d.typeSyntax?.map toJson)  -- superseded by typeFull
      ++ optField "type_expr"    (d.typeExpr?.map toJson)
      ++ optField "value_expr"   (d.valueExpr?.map toJson)
      ++ optField "reducibility" (d.reducibility?.map jstr)
      ++ optField "safety"       (d.safety?.map jstr))

-- ---------------------------------------------------------------------------
-- CommandRecord
-- ---------------------------------------------------------------------------

instance : ToJson CommandRecord where
  toJson c : Json :=
    let base : Fields := [
      ("id",            jstr c.id),
      ("index",         jnat c.index),
      ("kind",          jstr c.kind),
      --("source",        jstr c.source),
      --("source_origin", jstr c.sourceOrigin),
      ("declarations",  toJson c.declarations),
      ("tactics",       toJson c.tactics),
      ("messages",      toJson c.messages)
    ]
    fieldsToJson (base
      ++ optField "range"     (c.range?.map toJson)
      ++ optField "initialGoalId" (c.initialGoalTactic?.map jstr)
      -- ++ optField "reprint"   (c.reprint?.map jstr)
      ++ optField "namespace" (c.namespace?.map jstr))

-- ---------------------------------------------------------------------------
-- PackageMetadata / ExtractionMetadata
-- ---------------------------------------------------------------------------

instance : ToJson PackageMetadata where
  toJson p : Json :=
    let base : Fields := [("name", jstr p.name)]
    fieldsToJson (base ++ optField "revision" (p.revision?.map jstr))

instance : ToJson ExtractionMetadata where
  toJson m : Json :=
    let base : Fields := [
      ("schema_version",       jstr m.schemaVersion),
      ("extractor_version",    jstr m.extractorVersion),
      ("lean_version",         jstr m.leanVersion),
      ("toolchain",            jstr m.toolchain),
      ("project_root",         jstr m.projectRoot),
      ("source_file",          jstr m.sourceFile),
      ("source_file_relative", jstr m.sourceFileRelative),
      ("module_name",          jstr m.moduleName),
      ("packages",             toJson m.packages),
      ("extracted_at",         jstr m.extractedAt),
      ("cli_args",             toJson m.cliArgs)
    ]
    fieldsToJson (base
      ++ optField "lake_manifest_hash" (m.lakeManifestHash?.map jstr)
      ++ optField "project_git_commit" (m.projectGitCommit?.map jstr))

-- ---------------------------------------------------------------------------
-- FileSummary
-- ---------------------------------------------------------------------------

instance : ToJson FileSummary where
  toJson s : Json := fieldsToJson [
    ("source_file",       jstr s.sourceFile),
    ("module_name",       jstr s.moduleName),
    ("status",            jstr s.status),
    ("command_count",     jnat s.commandCount),
    ("declaration_count", jnat s.declarationCount),
    ("tactic_count",      jnat s.tacticCount),
    ("error_count",       jnat s.errorCount)
  ]

-- ---------------------------------------------------------------------------
-- JSONL record wrapper
--
-- Takes a Json payload (e.g. result of `toJson record`) and wraps it with
-- the standard JSONL envelope fields at the top level.
-- Payload must be a Json.obj; extracts fields via Std.TreeMap.Raw.toList.
-- ---------------------------------------------------------------------------

def jsonlRecordToJson
    (schemaVersion sourceFile moduleName recordType : String)
    (payload : Json)
    : Json :=
  let envelope : Fields := [
    ("schema_version", jstr schemaVersion),
    ("record",         jstr recordType),
    ("source_file",    jstr sourceFile),
    ("module",         jstr moduleName)
  ]
  let payloadFields : Fields := match payload with
    | .obj kvs => kvs.toList.map (fun (k, v) => (k, v))
    | _        => [("payload", payload)]
  fieldsToJson (envelope ++ payloadFields)

end LeanKg
