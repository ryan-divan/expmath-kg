// Resolve lean_refs, uses, and proves properties into graph relationships,
// but only when the target is unambiguous.
//
// lean_refs:
//   Entity.lean_refs contains Lean declaration names.
//   Creates: (:LeanDeclaration)-[:FORMALIZES]->(:Entity)
//   Only resolves if exactly one LeanDeclaration has that name.
//
// uses:
//   Entity.uses contains LaTeX labels.
//   Creates: (:Entity)-[:USES]->(:Entity)
//   Only resolves if exactly one Entity has that label.
//
// proves:
//   Entity.proves contains LaTeX labels.
//   Creates: (:Entity)-[:PROVES]->(:Entity)
//   Only resolves if exactly one Entity has that label.

CALL () {
  MATCH (latexNode:NaturalLanguageEntity)
  UNWIND coalesce(latexNode.lean_refs, []) AS rawLeanName

  WITH latexNode,
       trim(toString(rawLeanName)) AS leanName

  WHERE leanName IS NOT NULL
    AND leanName <> ""

  MATCH (candidate:FormalLanguageEntity)
  WHERE (candidate:LeanDeclaration OR candidate:ExternalDeclaration)
    AND (
      candidate.name = leanName
      OR candidate.fqname = leanName
      OR candidate.name ENDS WITH "." + leanName
      OR candidate.fqname ENDS WITH "." + leanName
    )

  WITH latexNode,
       leanName,
       collect(DISTINCT candidate) AS candidates

  WHERE size(candidates) = 1

  WITH latexNode,
       leanName,
       candidates[0] AS formalNode

  MERGE (formalNode)-[rel:FORMALIZES]->(latexNode)
  
  RETURN count(rel) AS formalizes_edges
}

WITH formalizes_edges

CALL () {
  MATCH (src:NaturalLanguageEntity)
  UNWIND coalesce(src.uses, []) AS rawUsedLabel

  WITH src,
       trim(toString(rawUsedLabel)) AS usedLabel

  WHERE usedLabel IS NOT NULL
    AND usedLabel <> ""

  MATCH (candidate:NaturalLanguageEntity)
  WHERE usedLabel IN coalesce(candidate.labels, [])
    AND src.id <> candidate.id

  WITH src,
       usedLabel,
       collect(DISTINCT candidate) AS candidates

  WHERE size(candidates) = 1

  WITH src,
       usedLabel,
       candidates[0] AS dst

  MERGE (src)-[rel:USES]->(dst)

  RETURN count(rel) AS uses_edges
}

WITH formalizes_edges,
     uses_edges

CALL () {
  MATCH (src:NaturalLanguageEntity)
  UNWIND coalesce(src.proves, []) AS rawProvedLabel

  WITH src,
       trim(toString(rawProvedLabel)) AS provedLabel

  WHERE provedLabel IS NOT NULL
    AND provedLabel <> ""

  MATCH (candidate:NaturalLanguageEntity)
  WHERE provedLabel IN coalesce(candidate.labels, [])
    AND src.id <> candidate.id

  WITH src,
       provedLabel,
       collect(DISTINCT candidate) AS candidates

  WHERE size(candidates) = 1

  WITH src,
       provedLabel,
       candidates[0] AS dst

  MERGE (src)-[rel:PROVES]->(dst)

  RETURN count(rel) AS proves_edges
}

RETURN
  formalizes_edges,
  uses_edges,
  proves_edges;