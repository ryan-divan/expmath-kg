// =============================================================================
// Resolve dependent :FORMALIZES edges in the Lean/LaTeX knowledge graph
// -----------------------------------------------------------------------------
// Problem: within a "group" (LeanDeclaration nodes connected via :FORMALIZES
// to the same NaturalLanguageEntity), some LeanDeclarations may :DEPENDS_ON
// each other. Only the "final" declaration in such a dependency chain (the
// one that nothing else in the group depends on) should keep a :FORMALIZES
// edge. Any declaration that another group member depends on gets its edge
// downgraded to :FORMALIZES_DEPENDENTLY instead.
//
// Direction conventions:
//   (:LeanDeclaration)-[:FORMALIZES]->(:NaturalLanguageEntity)
//   (dependent:LeanDeclaration)-[:DEPENDS_ON]->(dependency:LeanDeclaration)
//
// Safe to re-run: once an edge is converted to :FORMALIZES_DEPENDENTLY, it no
// longer matches the :FORMALIZES pattern below, so subsequent runs leave it
// alone. MERGE (rather than CREATE) guards against duplicate edges if a prior
// run was interrupted partway through.
//
// :FORMALIZES has no properties in this schema, so nothing needs to be copied
// over during the conversion.
// =============================================================================

// -----------------------------------------------------------------------------
// STEP 1 (optional but recommended): PREVIEW the edges that will be converted.
// Run this first and eyeball the results before running the mutation below.
// Comment this block out (or just don't run it) once you're confident.
// -----------------------------------------------------------------------------
CALL () {
MATCH (ld:LeanDeclaration)-[f:FORMALIZES]->(nle:NaturalLanguageEntity)
MATCH (other:LeanDeclaration)-[:FORMALIZES]->(nle)
WHERE other <> ld
  AND (other)-[:DEPENDS_ON]->(ld)   // some other group member depends on ld
RETURN DISTINCT ld.name AS declarationToDemote, nle.name AS entity
ORDER BY entity, declarationToDemote
}

// -----------------------------------------------------------------------------
// STEP 2: MUTATE. For every (ld, nle) pair where some other LeanDeclaration
// in the same formalization group depends on ld, replace ld's :FORMALIZES
// edge to nle with a :FORMALIZES_DEPENDENTLY edge (same direction).
//
// ld is left with a plain :FORMALIZES edge only if no other group member
// depends on it -- i.e., it's the "final" declaration in its dependency chain.
// -----------------------------------------------------------------------------
CALL () {
MATCH (ld:LeanDeclaration)-[f:FORMALIZES]->(nle:NaturalLanguageEntity)
MATCH (other:LeanDeclaration)-[:FORMALIZES]->(nle)
WHERE other <> ld
  AND (other)-[:DEPENDS_ON]->(ld)
WITH DISTINCT ld, nle, f
MERGE (ld)-[:FORMALIZES_DEPENDENTLY]->(nle)
DELETE f
}

RETURN count(declarationToDemote) AS demotedEdges;