// Resolve lean_refs, uses, and proves properties into graph relationships,
// but only when the target is unambiguous.
//
// lean_refs:
//   Entity.lean_refs contains Lean declaration names.
//   Creates: (:LeanDeclaration)-[:FORMALIZES]->(:Entity)
//   Resolves to a real declaration only if exactly one LeanDeclaration or
//   ExternalDeclaration matches. Otherwise -- zero matches, or several --
//   an ExternalDeclaration placeholder is created under the key
//   "__unknown_module__::<name>", exactly as the dependency import does for a
//   dangling Lean->Lean reference, and the FORMALIZES edge is written with
//   resolution_status "unresolved" / "ambiguous". Every \lean{...} therefore
//   ends up represented in the graph rather than silently dropped.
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

  SET rel.resolution_status =
        CASE WHEN coalesce(formalNode.is_unresolved, false)
             THEN "unresolved"
             ELSE "resolved"
        END

  RETURN count(rel) AS formalizes_edges
}

WITH formalizes_edges

// Promote placeholders whose declaration has since been ingested.
//
// lean/postprocess/01_resolve_external.cypher does the equivalent job for
// dependency placeholders, but it cannot do this one: it is scoped to
// (:LeanDeclaration)-[:DEPENDS_ON]->(ext) and explicitly skips
// ext.module = "__unknown_module__", which is every blueprint placeholder,
// since a \lean{...} carries no module. So the promotion lives here, keyed on
// name alone, and re-running this script is what performs it.
CALL () {
  MATCH (ext:ExternalDeclaration)-[old:FORMALIZES]->(latexNode:NaturalLanguageEntity)
  WHERE coalesce(ext.is_unresolved, false)

  WITH ext, old, latexNode, properties(old) AS oldProps, ext.name AS leanName

  OPTIONAL MATCH (dst:LeanDeclaration)
  WHERE dst.name = leanName
    OR dst.fqname = leanName
    OR dst.name ENDS WITH "." + leanName
    OR dst.fqname ENDS WITH "." + leanName

  WITH ext, old, latexNode, oldProps,
       [x IN collect(DISTINCT dst) WHERE x IS NOT NULL] AS candidates

  // Same one-target rule as everywhere else: an ambiguous name stays a placeholder.
  WITH ext, old, latexNode, oldProps,
       CASE WHEN size(candidates) = 1 THEN candidates[0] ELSE null END AS dst

  FOREACH (_ IN CASE WHEN dst IS NULL THEN [] ELSE [1] END |
    MERGE (dst)-[newRel:FORMALIZES]->(latexNode)
    SET newRel += oldProps,
        newRel.resolution_status = "resolved",
        newRel.recovered_from_external = true
    DELETE old
  )

  RETURN
    count(*) AS placeholders_examined,
    sum(CASE WHEN dst IS NULL THEN 0 ELSE 1 END) AS promoted_formalizes_edges
}

WITH formalizes_edges, placeholders_examined, promoted_formalizes_edges

// A \lean{...} naming a declaration that was never ingested used to be dropped
// silently by the bare MATCH above: no node, no edge, no record that the
// blueprint had asked for it. Mirror what the dependency import does for a
// dangling Lean->Lean reference (see lean/import/05_external_declaration.cypher)
// and stand up the same ExternalDeclaration placeholder, keyed the same way, so
// a blueprint reference and a dependency reference to the same un-ingested
// constant converge on one node.
CALL () {
  MATCH (latexNode:NaturalLanguageEntity)
  UNWIND coalesce(latexNode.lean_refs, []) AS rawLeanName

  WITH latexNode,
       trim(toString(rawLeanName)) AS leanName

  WHERE leanName IS NOT NULL
    AND leanName <> ""

  // OPTIONAL, unlike the resolved block above: the zero-candidate case is
  // exactly the one this block exists to catch.
  OPTIONAL MATCH (candidate:FormalLanguageEntity)
  WHERE (candidate:LeanDeclaration OR candidate:ExternalDeclaration)
    AND (
      candidate.name = leanName
      OR candidate.fqname = leanName
      OR candidate.name ENDS WITH "." + leanName
      OR candidate.fqname ENDS WITH "." + leanName
    )

  WITH latexNode,
       leanName,
       [x IN collect(DISTINCT candidate) WHERE x IS NOT NULL] AS candidates

  // Same predicate as the dependency path: 0 candidates is unresolved, >1 is
  // ambiguous, and both get a placeholder rather than being discarded.
  WHERE size(candidates) <> 1

  // A blueprint \lean{...} carries no module, which is the same situation the
  // dependency path handles with its "__unknown_module__" placeholder.
  MERGE (ext:ExternalDeclaration {
    key: "__unknown_module__::" + leanName
  })
  // Records that this placeholder was demanded by a blueprint rather than by a
  // Lean file. ON CREATE only, so a node the dependency import already stood up
  // keeps its own provenance. Must sit directly after its MERGE.
  ON CREATE SET ext.created_by = "blueprint_lean_ref"
  SET ext:FormalLanguageEntity
  SET
    ext.name = leanName,
    ext.module = "__unknown_module__",
    ext.lookup_module = "__unknown_module__",
    ext.fqname =
      CASE
        WHEN toString(leanName) STARTS WITH "__unknown_module__." THEN toString(leanName)
        ELSE "__unknown_module__." + toString(leanName)
      END,
    ext.is_unresolved = true,
    ext.resolution_status =
      CASE
        WHEN size(candidates) = 0 THEN "unresolved"
        ELSE "ambiguous"
      END,
    ext.candidate_count = size(candidates)

  MERGE (ext)-[rel:FORMALIZES]->(latexNode)

  SET rel.resolution_status =
        CASE
          WHEN size(candidates) = 0 THEN "unresolved"
          ELSE "ambiguous"
        END,
      rel.lean_ref = leanName

  RETURN count(rel) AS unresolved_formalizes_edges
}

WITH formalizes_edges,
     placeholders_examined,
     promoted_formalizes_edges,
     unresolved_formalizes_edges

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
     placeholders_examined,
     promoted_formalizes_edges,
     unresolved_formalizes_edges,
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
  placeholders_examined,
  promoted_formalizes_edges,
  unresolved_formalizes_edges,
  uses_edges,
  proves_edges;