// Query parameters:
// 
// :param doc => parsed JSON object from lean-kg
// :param keepKinds => list of entity kinds to be preserved by the KG

WITH $declarations AS declarations, $moduleName AS moduleName

// Resolve existing dependency references between LeanDeclaration nodes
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
     END AS lookupModule

WHERE refName IS NOT NULL
  AND refName <> ""

CALL (sourceDeclarationId, refName, lookupModule) {
  MATCH (src:LeanDeclaration {id: sourceDeclarationId})

  OPTIONAL MATCH (candidate:LeanDeclaration)
  WHERE candidate.name = refName
    AND candidate.module = lookupModule

  WITH src, candidate
  LIMIT 2

  WITH src,
       [x IN collect(DISTINCT candidate) WHERE x IS NOT NULL] AS candidates

  WITH src,
       CASE
         WHEN size(candidates) = 1 THEN candidates[0]
         ELSE null
       END AS dst

  FOREACH (_ IN CASE WHEN dst IS NULL THEN [] ELSE [1] END |
    MERGE (src)-[rel:DEPENDS_ON]->(dst)
    SET rel.resolution_status = "resolved"
  )

  RETURN
    CASE WHEN dst IS NULL THEN 0 ELSE 1 END AS resolved
} IN TRANSACTIONS OF $txRows ROWS

// Return summary of the operations
RETURN
  moduleName,
  coalesce(sum(resolved), 0) AS resolved_dependency_edges;