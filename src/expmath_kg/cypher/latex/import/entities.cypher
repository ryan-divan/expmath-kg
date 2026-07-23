// Query parameters:
//
// :param entities => a batch (subset) of doc.entities from latex-kg
// :param keepKinds => list of entity kinds to be preserved by the KG
// :param tex => tex source lines

WITH $entities AS entities, $keepKinds AS keepKinds, coalesce($tex, []) AS tex

// Create RawEntity nodes for this batch of entities
CALL (entities) {
  UNWIND entities AS entity
  MERGE (e:RawEntity {id: entity.id})
  SET e += entity
}

// Filter nodes to keep only those specified in keepKinds
CALL (entities, keepKinds, tex) {
  UNWIND entities AS e
  WITH e, keepKinds, tex
  WHERE e.kind IN keepKinds

  // Extract the source_tex for each kept entity
  WITH e,
       tex,
       CASE WHEN e.start IS NULL THEN null ELSE e.start[0] END AS sl,
       CASE WHEN e.start IS NULL THEN null ELSE e.start[1] END AS sc,
       CASE WHEN e.end IS NULL THEN null ELSE e.end[0] END AS el,
       CASE WHEN e.end IS NULL THEN null ELSE e.end[1] END AS ec

  WITH e,
       sl, sc, el, ec,
       CASE
         WHEN sl IS NULL
           OR sc IS NULL
           OR el IS NULL
           OR ec IS NULL
           OR sl < 0
           OR el < sl
           OR el >= size(tex)
         THEN null

         WHEN sl = el
         THEN substring(tex[sl], sc, ec - sc)

         WHEN el = sl + 1
         THEN substring(tex[sl], sc)
              + "\n"
              + substring(tex[el], 0, ec)

         ELSE substring(tex[sl], sc)
              + "\n"
              + string.join(tex[(sl + 1)..el], "\n")
              + "\n"
              + substring(tex[el], 0, ec)
       END AS source_tex

  MERGE (n:Entity {id: e.id})
  SET n:NaturalLanguageEntity
  SET n += e
  // Content field to be set downstream
  SET n.content = source_tex
  RETURN count(n) AS final_nodes
}

RETURN final_nodes;
