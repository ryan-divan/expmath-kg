// =============================================================================
// Visualize the formalization graph plus DEPENDS_ON edges *within* groups
// -----------------------------------------------------------------------------
// Base graph: all :FORMALIZES / :WEAKLY_FORMALIZES edges
//   (:LeanDeclaration)-[:FORMALIZES|WEAKLY_FORMALIZES]->(:NaturalLanguageEntity)
//
// Additional edges shown: :DEPENDS_ON edges between two LeanDeclaration nodes,
// but ONLY when both nodes are already part of the same "formalization group" --
// i.e. both have a FORMALIZES/WEAKLY_FORMALIZES edge to the SAME
// NaturalLanguageEntity node. This is a stricter condition than "both nodes
// appear somewhere in the displayed graph": it specifically requires a shared
// NaturalLanguageEntity, matching the group structure used when resolving
// dependent FORMALIZES edges earlier (see the WEAKLY_FORMALIZES script).
//
// DEPENDS_ON edges between LeanDeclarations that don't share a common
// NaturalLanguageEntity are excluded, even if both nodes are otherwise
// visible in the graph via unrelated formalization edges.
// =============================================================================

CALL () {

  // -----------------------------------------------------------------------
  // Branch 1: the base formalization graph (unchanged from the original
  // visualization query) -- every FORMALIZES / WEAKLY_FORMALIZES edge.
  // -----------------------------------------------------------------------
  MATCH p=(a)-[:FORMALIZES|WEAKLY_FORMALIZES]->(b)
  RETURN p

  UNION ALL

  // -----------------------------------------------------------------------
  // Branch 2: DEPENDS_ON edges restricted to LeanDeclaration pairs (x, y)
  // that share a common NaturalLanguageEntity (nle) via a FORMALIZES-type
  // edge -- i.e. x and y belong to the same formalization group.
  //
  // The pattern (x)-[...]->(nle)<-[...]-(y) enforces "same nle node,"
  // not merely "each connected to some nle somewhere."
  //
  // x <> y excludes the trivial case of a node being compared to itself.
  // -----------------------------------------------------------------------
  MATCH (x:LeanDeclaration)-[:FORMALIZES|WEAKLY_FORMALIZES]->(nle:NaturalLanguageEntity)
        <-[:FORMALIZES|WEAKLY_FORMALIZES]-(y:LeanDeclaration)
  WHERE x <> y

  // Only keep pairs that actually have a DEPENDS_ON edge between them.
  MATCH p=(x)-[:DEPENDS_ON]->(y)

  // DISTINCT guards against duplicate paths if x and y share more than one
  // common NaturalLanguageEntity (Branch 2's first MATCH would otherwise
  // produce one row per shared entity, not one row per (x, y) pair).
  RETURN DISTINCT p
}

RETURN p;
