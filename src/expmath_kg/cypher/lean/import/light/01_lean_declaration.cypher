// Query parameters:
// 
// :param doc => parsed JSON object from lean-kg

WITH $declarations AS declarations, $moduleName AS moduleName

// Create nodes for LeanDeclaration objects 
CALL (declarations, moduleName) {
  UNWIND declarations as d

  WITH moduleName, d,
       moduleName + "::" + d.id AS declarationId

  MERGE (decl:LeanDeclaration {id: declarationId})
  SET decl:FormalLanguageEntity
  SET
    decl.local_id = d.id,
    decl.name = d.name,
    decl.kind = d.kind,
    decl.module = moduleName,
    decl.doc_string = d.doc_string,
    // The extractor no longer emits type_syntax or type_pretty; it emits typeFull
    // (Meta.ppExpr with pp.notation := false) under LeanFinder's own field name.
    // Property kept snake_case to match its siblings (doc_string, local_id, ...).
    decl.type_full = d.typeFull,

    // fully qualified name, including module prefix if not already present
    decl.fqname =
      CASE
        WHEN d.name IS NULL THEN null
        WHEN toString(d.name) STARTS WITH moduleName + "." THEN toString(d.name)
        ELSE moduleName + "." + toString(d.name)
      END,

    // Compiler-generated declarations (recursors, .eq_1 equation lemmas,
    // congr_simp, projections) render to the same text as the theorem they were
    // generated from, so anything that reads declaration text needs to be able to
    // exclude them. Without this the light path can only do that by going back to
    // the lean-kg JSON.
    decl.is_generated = coalesce(d.is_generated, false),

    // Both halves. `d.dependencies` are the constants in the declaration's TYPE;
    // `d.proof_dependencies` are those in its VALUE. They overlap on common
    // constants (Nat, LE.le, instances), so the union is de-duplicated.
    // `dependencies` used to hold the type half alone while `dependency_count`
    // counted both, so the list and its own count disagreed.
    decl.dependencies =
      coll.distinct(
        [x IN coalesce(d.dependencies, []) + coalesce(d.proof_dependencies, [])
         WHERE x IS NOT NULL
         | toString(x)]),

    // Kept separately so callers that need one half are not forced to re-derive it.
    decl.statement_dependencies =
      [x IN coalesce(d.dependencies, [])
       WHERE x IS NOT NULL
       | toString(x)],

    decl.proof_dependencies =
      [x IN coalesce(d.proof_dependencies, [])
       WHERE x IS NOT NULL
       | toString(x)],

    decl.dependency_count = size(coalesce(d.dependency_refs, [])) + size(coalesce(d.proof_dependency_refs, [])),
    decl.content = d.source,
    decl.statement = coalesce(d.statement, d.source),
    decl.proof = d.proof

  RETURN count(decl) AS declaration_nodes
}

RETURN
  declaration_nodes;
