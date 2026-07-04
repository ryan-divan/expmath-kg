// Lean KG post-processing Cypher script

// Mark internal modules as having their imports resolved.
MATCH (m:LeanModule)
WHERE coalesce(m.is_external, false) = false
  AND coalesce(m.imports_resolved, false) = false

WITH elementId(m) AS moduleElementId

CALL (moduleElementId) {
  MATCH (m)
  WHERE elementId(m) = moduleElementId

  SET m.imports_resolved = true

  RETURN 1 AS marked
} IN TRANSACTIONS OF 1000 ROWS

RETURN
  toInteger(ceil(toFloat(count(marked)) / 1000.0)) AS mark_imports_batches,
  count(marked) AS modules_marked_imports_resolved;