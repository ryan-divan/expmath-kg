// Lean KG post-processing Cypher script

// Delete ExternalDeclaration nodes that nothing points at any more.
//
// The guard used to be "no incoming DEPENDS_ON from a LeanDeclaration", which
// was right when the dependency import was the only thing creating these nodes.
// bipartite/resolve_blueprint.cypher now also stands one up for a \lean{...}
// naming an un-ingested declaration, and that node's only edge is an OUTGOING
// (ext)-[:FORMALIZES]->(:NaturalLanguageEntity) -- so the old guard deleted it,
// silently taking the blueprint's reference with it. Require the node to be
// genuinely isolated instead, in either direction.

MATCH (ext:ExternalDeclaration)
WHERE NOT EXISTS {
  MATCH (:LeanDeclaration)-[:DEPENDS_ON]->(ext)
}
AND NOT EXISTS {
  MATCH (ext)-[:FORMALIZES]->(:NaturalLanguageEntity)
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
