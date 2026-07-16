// --- Phase 1: cheap pass — find qualifying NL nodes by count only ---
CALL () {
  MATCH (nl:NaturalLanguageEntity)<-[:FORMALIZES|FORMALIZES_DEPENDENTLY]-(fl:FormalLanguageEntity)
  WITH nl, count(DISTINCT fl) AS flCount
  WHERE flCount > 1
  RETURN nl
}

// --- Phase 2: full pass — only over the reduced set of qualifying nl nodes ---
WITH nl
MATCH (nl)<-[:FORMALIZES|FORMALIZES_DEPENDENTLY]-(fl:FormalLanguageEntity)
WITH nl, collect(DISTINCT fl) AS flNodes

// Build the per-group JSON object (unchanged from before)
WITH nl, flNodes,
  {
    nl_node: {
      id: nl.id,
      name: nl.name,
      type: nl.subkind,
      content: nl.content
    },
    fl_nodes: [f IN flNodes | {
      id: f.id,
      name: f.name,
      type: f.kind,
      doc_string: f.doc_string,
      content: f.content,
      dependencies: [(f)-[:DEPENDS_ON]->(dep) WHERE dep IN flNodes | dep.name]
    }]
  } AS resultObj

// Aggregate all three in one pass so the ordering stays aligned across them
WITH collect(resultObj) AS results,
     collect(nl.id) AS nlIds,
     collect([f IN flNodes | f.id]) AS flIds

RETURN results, nlIds, flIds