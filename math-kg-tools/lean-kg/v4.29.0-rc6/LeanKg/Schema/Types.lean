/-
  LeanKg.Schema.Types - Internal extracted data structures.

  These are the canonical internal representations. JSON encoders live in
  Schema.Json. Nothing outside Schema/ should build Json objects directly
  from extraction data.
-/

namespace LeanKg

-- ---------------------------------------------------------------------------
-- Source positions
-- ---------------------------------------------------------------------------

structure SourcePosition where
  line       : Nat
  column     : Nat
  byteOffset : Nat
  deriving Repr, BEq

structure SourceRange where
  start : SourcePosition
  stop  : SourcePosition
  deriving Repr, BEq

-- ---------------------------------------------------------------------------
-- Syntax record
-- ---------------------------------------------------------------------------

inductive SyntaxRecord where
  | node    (kind : String) (range? : Option SourceRange) (children : Array SyntaxRecord)
  | atom    (value : String) (range? : Option SourceRange)
  | ident   (raw : String) (value : String) (range? : Option SourceRange)
  | missing
  | truncated (depth : Nat)
  deriving Repr, Nonempty

-- ---------------------------------------------------------------------------
-- Expr / Level records
-- ---------------------------------------------------------------------------

inductive LevelRecord where
  | zero
  | succ   (l : LevelRecord)
  | max    (a b : LevelRecord)
  | imax   (a b : LevelRecord)
  | param  (name : String)
  | mvar   (name : String)
  | truncated (depth : Nat)
  deriving Repr, Nonempty

inductive ExprRecord where
  | bvar   (idx : Nat)
  | fvar   (id : String)
  | mvar   (id : String)
  | sort   (level : LevelRecord)
  | const  (name : String) (levels : Array LevelRecord)
  | app    (fn : ExprRecord) (arg : ExprRecord)
  | lam    (binderName : String) (binderInfo : String)
            (domain : ExprRecord) (body : ExprRecord)
  | forall_ (binderName : String) (binderInfo : String)
             (domain : ExprRecord) (body : ExprRecord)
  | letE   (name : String) (type : ExprRecord) (value : ExprRecord) (body : ExprRecord)
  | litNat (n : Nat)
  | litStr (s : String)
  | mdata  (key : String) (expr : ExprRecord)
  | proj   (typeName : String) (idx : Nat) (expr : ExprRecord)
  | truncated (depth : Nat)
  deriving Repr, Nonempty

inductive SurfaceExprRecord where
  | ident (name : String)
  | global_ (name : String) (module? : Option String)
  | sort (name : String)
  | litNat (n : Nat)
  | litStr (s : String)
  | app (fn : SurfaceExprRecord) (args : Array SurfaceExprRecord)
  | op (op : String) (args : Array SurfaceExprRecord)
  | binder (kind : String) (name : String) (binderInfo : String)
      (domain : SurfaceExprRecord) (body : SurfaceExprRecord)
  | letE (name : String) (type : SurfaceExprRecord) (value : SurfaceExprRecord)
      (body : SurfaceExprRecord)
  | proj (typeName : String) (idx : Nat) (expr : SurfaceExprRecord)
  | mvar (name : String)
  | bvar (idx : Nat)
  | truncated (depth : Nat)
  deriving Repr, Nonempty

-- ---------------------------------------------------------------------------
-- Hypothesis and goal records
-- ---------------------------------------------------------------------------

structure HypothesisRecord where
  fvarId               : String
  userName             : String
  binderInfo           : String       -- "default" | "implicit" | "strictImplicit" | "instImplicit"
  kind                 : String       -- "cdecl" | "ldecl"
  isImplementationDetail : Bool
  typePretty           : String
  typeSyntax?          : Option SurfaceExprRecord := none
  typeExpr?            : Option ExprRecord := none
  valuePretty?         : Option String   -- for let-bindings
  valueSyntax?         : Option SurfaceExprRecord := none
  valueExpr?           : Option ExprRecord
  deriving Repr

structure GoalRecord where
  mvarId       : String
  tag?         : Option String
  targetPretty : String
  targetSyntax? : Option SurfaceExprRecord := none
  targetExpr?  : Option ExprRecord := none
  hypotheses   : Array HypothesisRecord
  deriving Repr

-- ---------------------------------------------------------------------------
-- Message / diagnostic record
-- ---------------------------------------------------------------------------

structure MessageRecord where
  severity : String     -- "error" | "warning" | "info"
  range?   : Option SourceRange
  text     : String
  deriving Repr

-- ---------------------------------------------------------------------------
-- Tactic record
-- ---------------------------------------------------------------------------

structure TacticRecord where
  id              : String
  commandId       : String
  declarationName? : Option String
  parentId?       : Option String
  prevSiblingId?  : Option String
  nextSiblingId?  : Option String
  childIds        : Array String
  depth           : Nat
  siblingIndex    : Nat
  siblingCount    : Nat
  indexInCommand  : Nat
  role            : String    -- "proof" | "sequence" | "branch" | "tactic"
  branchLabel?    : Option String
  range?          : Option SourceRange
  --source          : String
  --sourceOrigin    : String    -- "slice" | "reprint" | "unknown"
  --reprint?        : Option String
  syntaxRec       : SyntaxRecord
  syntaxKind      : String
  elaborator      : String
  elaborationMatched : Bool
  isUserFacing    : Bool
  isWrapper       : Bool
  -- NOTE: we only have Some goalsBefore for the initial goal state.  Any step after that
  --       only has goalsAfter since goalsBefore is the goalsAfter for the previous tactic.
  --       Storing goalsBefore is redundant with the previous tactic
  goalsBefore?    : Option (Array GoalRecord)
  goalsAfter      : Array GoalRecord
  deriving Repr

-- ---------------------------------------------------------------------------
-- Declaration record
-- ---------------------------------------------------------------------------

structure ReferenceRecord where
  name    : String
  module? : Option String
  deriving Repr

structure DeclarationRecord where
  id           : String
  name         : String
  commandId    : String
  kind         : String    -- "theorem" | "def" | "axiom" | "opaque" | "inductive" | "ctor" | "recursor" | "quot" | "unknown"
  range?       : Option SourceRange
  source?      : Option String
  -- Source-text slice up to (not including) the declaration's value node
  -- (`:=`/equations/`where`), and the value node's own slice. Only split
  -- when the command contains exactly one such node - see
  -- `Declaration.findDeclValNode?`. Otherwise `statementSource?` falls back
  -- to the full `source?` and `proofSource?` is `none`.
  statementSource? : Option String := none
  proofSource?     : Option String := none
  docString?   : Option String
  attributes   : Array String
  isGenerated  : Bool
  parentName?  : Option String
  typePretty   : String
  -- `Meta.ppExpr` with `pp.notation := false` - real binder names, no de Bruijn
  -- indices, instance plumbing suppressed, constants printed by name. This is
  -- the field the KG pipeline embeds; see `Extract/Declaration.ppExprFullIO`.
  typeFull : String := ""
  typeSyntax?  : Option SurfaceExprRecord := none
  typeExpr?    : Option ExprRecord := none
  valueExpr?   : Option ExprRecord
  levelParams  : Array String
  dependencies : Array String
  dependencyRefs : Array ReferenceRecord := #[]
  proofDependencies : Array String := #[]
  proofDependencyRefs : Array ReferenceRecord := #[]
  reducibility? : Option String
  safety?      : Option String
  deriving Repr

-- ---------------------------------------------------------------------------
-- Command record
-- ---------------------------------------------------------------------------

structure CommandRecord where
  id           : String
  index        : Nat
  kind         : String
  range?       : Option SourceRange
  --source       : String
  --sourceOrigin : String
  --reprint?     : Option String
  namespace?   : Option String
  declarations : Array DeclarationRecord
  tactics      : Array TacticRecord
  messages     : Array MessageRecord
  initialGoalTactic? : Option String
  deriving Repr

-- ---------------------------------------------------------------------------
-- Package and extraction metadata
-- ---------------------------------------------------------------------------

structure PackageMetadata where
  name     : String
  revision? : Option String
  deriving Repr

structure ExtractionMetadata where
  schemaVersion        : String
  extractorVersion     : String
  leanVersion          : String
  toolchain            : String
  projectRoot          : String
  sourceFile           : String
  sourceFileRelative   : String
  moduleName           : String
  lakeManifestHash?    : Option String
  projectGitCommit?    : Option String
  packages             : Array PackageMetadata
  extractedAt          : String
  cliArgs              : Array String
  deriving Repr

-- ---------------------------------------------------------------------------
-- File summary
-- ---------------------------------------------------------------------------

structure FileSummary where
  sourceFile       : String
  moduleName       : String
  status           : String    -- "ok" | "partial" | "error"
  commandCount     : Nat
  declarationCount : Nat
  tacticCount      : Nat
  errorCount       : Nat
  deriving Repr

end LeanKg
