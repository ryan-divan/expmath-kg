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

// Fetch the full :CONTAINS subgraph rooted at the group's NL node. *0..
// includes nl itself when it has no children.
CALL (nl) {
  MATCH (nl)-[:CONTAINS*0..]->(containedNode)
  RETURN collect(DISTINCT containedNode) AS containsNodes
}

// Collect every direct :CONTAINS edge whose endpoints belong to the rooted
// subgraph. The aggregate still returns an empty list for a root with no edges.
CALL (containsNodes) {
  UNWIND containsNodes AS parent
  MATCH (parent)-[:CONTAINS]->(child)
  WHERE child IN containsNodes
  RETURN collect(DISTINCT {
    type: "CONTAINS",
    source_id: parent.id,
    target_id: child.id
  }) AS containsRelations
}

// Build the per-group JSON object, including the rooted :CONTAINS subgraph.
WITH nl, flNodes, containsNodes, containsRelations,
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
      fqname: f.fqname,
      module: f.module,
      type: f.kind,
      doc_string: f.doc_string,
      content: f.content,
      dependencies: [(f)-[:DEPENDS_ON]->(dep) WHERE dep IN flNodes | dep.name]
    }],
    contains_nodes: [n IN containsNodes | {
      id: n.id,
      name: n.name,
      kind: n.kind,
      type: n.subkind,
      content: n.content,
      labels: labels(n),
      fqname: n.fqname,
      module: n.module
    }],
    contains_relations: containsRelations
  } AS resultObj

// Aggregate all three in one pass so the ordering stays aligned across them
WITH collect(resultObj) AS results,
     collect(nl.id) AS nlIds,
     collect([f IN flNodes | f.id]) AS flIds

RETURN results, nlIds, flIds
