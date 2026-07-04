// Lean KG post-processing Cypher script

// Delete ExternalDeclaration nodes with no incoming DEPENDS_ON edges.

MATCH (ext:ExternalDeclaration)
WHERE NOT EXISTS {
  MATCH (:LeanDeclaration)-[:DEPENDS_ON]->(ext)
}

WITH elementId(ext) AS extElementId

CALL (extElementId) {
  MATCH (ext)
  WHERE elementId(ext) = extElementId

  DETACH DELETE ext

  RETURN 1 AS deleted
} IN TRANSACTIONS OF 1000 ROWS

RETURN
  toInteger(ceil(toFloat(count(deleted)) / 1000.0)) AS cleanup_batches,
  count(deleted) AS external_declarations_deleted;
