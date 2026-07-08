// =============================================================================
// Visualize the formalization graph plus DEPENDS_ON edges *within* groups
// -----------------------------------------------------------------------------
// Base graph: all :FORMALIZES / :FORMALIZES_DEPENDENTLY edges
//   (:LeanDeclaration)-[:FORMALIZES|FORMALIZES_DEPENDENTLY]->(:NaturalLanguageEntity)
//
// Additional edges shown: :DEPENDS_ON edges between two LeanDeclaration nodes,
// but ONLY when both nodes are already part of the same "formalization group" --
// i.e. both have a FORMALIZES/FORMALIZES_DEPENDENTLY edge to the SAME
// NaturalLanguageEntity node. This is a stricter condition than "both nodes
// appear somewhere in the displayed graph": it specifically requires a shared
// NaturalLanguageEntity, matching the group structure used when resolving
// dependent FORMALIZES edges earlier (see the FORMALIZES_DEPENDENTLY script).
//
// DEPENDS_ON edges between LeanDeclarations that don't share a common
// NaturalLanguageEntity are excluded, even if both nodes are otherwise
// visible in the graph via unrelated formalization edges.
// =============================================================================

CALL () {

  // -----------------------------------------------------------------------
  // Branch 1: the base formalization graph (unchanged from the original
  // visualization query) -- every FORMALIZES / FORMALIZES_DEPENDENTLY edge.
  // -----------------------------------------------------------------------
  MATCH p=(a)-[:FORMALIZES|FORMALIZES_DEPENDENTLY]->(b)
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
  MATCH (x:LeanDeclaration)-[:FORMALIZES|FORMALIZES_DEPENDENTLY]->(nle:NaturalLanguageEntity)
        <-[:FORMALIZES|FORMALIZES_DEPENDENTLY]-(y:LeanDeclaration)
  WHERE x <> y

  // Only keep pairs that actually have a DEPENDS_ON edge between them.
  MATCH p=(x)-[:DEPENDS_ON]->(y)

  // DISTINCT guards against duplicate paths if x and y share more than one
  // common NaturalLanguageEntity (Branch 2's first MATCH would otherwise
  // produce one row per shared entity, not one row per (x, y) pair).
  RETURN DISTINCT p
}

RETURN p;
