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
    decl.type_syntax =
      CASE
        WHEN d.type_syntax IS NULL THEN null
        ELSE apoc.convert.toJson(d.type_syntax)
      END,

    // fully qualified name, including module prefix if not already present
    decl.fqname =
      CASE
        WHEN d.name IS NULL THEN null
        WHEN toString(d.name) STARTS WITH moduleName + "." THEN toString(d.name)
        ELSE moduleName + "." + toString(d.name)
      END,

    decl.dependencies =
      [x IN coalesce(d.dependencies, [])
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
