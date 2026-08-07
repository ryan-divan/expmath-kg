// Query parameters:
// 
// :param doc => parsed JSON object from lean-kg
// :param keepKinds => list of entity kinds to be preserved by the KG

WITH $declarations AS declarations, $moduleName AS moduleName

// Create ExternalDeclaration nodes for dangling references
UNWIND coalesce(declarations, []) AS d

WITH moduleName, d,
     moduleName + "::" + d.id AS sourceDeclarationId

UNWIND coalesce(d.dependency_refs, []) + coalesce(d.proof_dependency_refs, []) AS ref

WITH sourceDeclarationId,
     moduleName,
     toString(ref.name) AS refName,
     CASE
       WHEN ref.module IS NULL OR toString(ref.module) = ""
       THEN moduleName
       ELSE toString(ref.module)
     END AS lookupModule,
     CASE
       WHEN ref.module IS NULL OR toString(ref.module) = ""
       THEN "__unknown_module__"
       ELSE toString(ref.module)
     END AS placeholderModule

WHERE refName IS NOT NULL
  AND refName <> ""

CALL (sourceDeclarationId, refName, lookupModule, placeholderModule) {
  MATCH (src:LeanDeclaration {id: sourceDeclarationId})

  OPTIONAL MATCH (candidate:LeanDeclaration)
  WHERE candidate.name = refName
    AND candidate.module = lookupModule

  WITH src, refName, lookupModule, placeholderModule, candidate
  LIMIT 2

  WITH src,
       refName,
       lookupModule,
       placeholderModule,
       size([x IN collect(DISTINCT candidate) WHERE x IS NOT NULL]) AS candidateCount

  WITH src,
       refName,
       lookupModule,
       placeholderModule,
       candidateCount

  WHERE candidateCount <> 1

  MERGE (ext:ExternalDeclaration {
    key: placeholderModule + "::" + refName
  })
  SET ext:FormalLanguageEntity
  SET
    ext.name = refName,
    ext.module = placeholderModule,
    ext.lookup_module = lookupModule,
    ext.fqname =
      CASE
        WHEN refName IS NULL THEN null
        WHEN toString(refName) STARTS WITH placeholderModule + "." THEN toString(refName)
        ELSE placeholderModule + "." + toString(refName)
      END,

    ext.is_unresolved = true,
    ext.resolution_status =
      CASE
        WHEN candidateCount = 0 THEN "unresolved"
        ELSE "ambiguous"
      END,
    ext.candidate_count = candidateCount

  MERGE (src)-[rel:DEPENDS_ON]->(ext)

  SET
    rel.resolution_status =
      CASE
        WHEN candidateCount = 0 THEN "unresolved"
        ELSE "ambiguous"
      END

  RETURN
    1 AS unresolved,
    // Always 0 on the light path. The full import also does
    //   MERGE (depModule:LeanModule {name: placeholderModule})
    //   MERGE (depModule)-[:CONTAINS]->(ext)
    // but the light schema has NO LeanModule nodes at all - module is a property
    // on the declaration (see the lean_declaration_module_name index), not a node.
    // Omitting the block is correct here; reporting links that were never created
    // was not, so this counts what actually happened.
    0 AS externalModuleLink
} IN TRANSACTIONS OF $txRows ROWS

// Return summary of the operations
RETURN
  moduleName,
  coalesce(sum(unresolved), 0) AS unresolved_dependency_edges,
  coalesce(sum(externalModuleLink), 0) AS external_declaration_module_links;