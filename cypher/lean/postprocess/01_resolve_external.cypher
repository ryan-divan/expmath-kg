// Lean KG post-processing Cypher script

// Resolve ExternalDeclaration to LeanDeclaration nodes, if possible.
MATCH (src:LeanDeclaration)-[oldRel:DEPENDS_ON]->(ext:ExternalDeclaration)
WHERE ext.module IS NOT NULL
  AND ext.module <> "__unknown_module__"

WITH
  elementId(src) AS srcElementId,
  elementId(oldRel) AS oldRelElementId,
  elementId(ext) AS extElementId,
  ext.name AS extName,
  ext.module AS extModule

CALL (srcElementId, oldRelElementId, extElementId, extName, extModule) {
  MATCH (src)
  WHERE elementId(src) = srcElementId

  MATCH ()-[oldRel]->()
  WHERE elementId(oldRel) = oldRelElementId

  MATCH (ext)
  WHERE elementId(ext) = extElementId

  OPTIONAL MATCH (dst:LeanDeclaration)
  WHERE dst.name = extName
    AND dst.module = extModule

  WITH src,
       oldRel,
       properties(oldRel) AS oldProps,
       [x IN collect(DISTINCT dst) WHERE x IS NOT NULL] AS candidates

  WITH src,
       oldRel,
       oldProps,
       CASE
         WHEN size(candidates) = 1 THEN candidates[0]
         ELSE null
       END AS dst

  FOREACH (_ IN CASE WHEN dst IS NULL THEN [] ELSE [1] END |
    MERGE (src)-[newRel:DEPENDS_ON]->(dst)
    SET newRel += oldProps,
        newRel.resolution_status = "resolved",
        newRel.recovered_from_external = true
  )

  FOREACH (_ IN CASE WHEN dst IS NULL THEN [] ELSE [1] END |
    DELETE oldRel
  )

  FOREACH (_ IN CASE WHEN dst IS NULL THEN [] ELSE [1] END |
    MERGE (srcModule:LeanModule {name: src.module})
    SET srcModule.imports_resolved = false
  )

  RETURN
    1 AS examined,
    CASE WHEN dst IS NULL THEN 0 ELSE 1 END AS resolved
} IN TRANSACTIONS OF 1000 ROWS

RETURN
  toInteger(ceil(toFloat(count(examined)) / 1000.0)) AS resolve_batches,
  count(examined) AS dangling_dependencies_examined,
  coalesce(sum(resolved), 0) AS dangling_dependencies_resolved;
