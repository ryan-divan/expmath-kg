// Lean KG post-processing Cypher script

// Clear previous IMPORTS_FROM only for modules whose imports are unresolved.
MATCH (m:LeanModule)
WHERE coalesce(m.is_external, false) = false
  AND coalesce(m.imports_resolved, false) = false

MATCH (m)-[r:IMPORTS_FROM]->(:LeanModule)

WITH elementId(r) AS relElementId

CALL (relElementId) {
  MATCH ()-[r]->()
  WHERE elementId(r) = relElementId

  DELETE r

  RETURN 1 AS deleted
} IN TRANSACTIONS OF 5000 ROWS

RETURN
  toInteger(ceil(toFloat(count(deleted)) / 5000.0)) AS clear_imports_batches,
  count(deleted) AS import_relationships_deleted;
