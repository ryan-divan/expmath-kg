// Lean KG post-processing Cypher script

// 4. Rebuild module-level IMPORTS_FROM edges from declaration-level DEPENDS_ON edges.
// Only modules with imports_resolved = false are rebuilt.

MATCH (m:LeanModule)
WHERE coalesce(m.is_external, false) = false
  AND coalesce(m.imports_resolved, false) = false

WITH m.name AS moduleName

CALL (moduleName) {
  MATCH (m:LeanModule {name: moduleName})

  MATCH (source:LeanDeclaration {module: moduleName})-[rel:DEPENDS_ON]->(target)

  WHERE target.module IS NOT NULL
    AND target.module <> ""
    AND target.module <> "__unknown_module__"
    AND target.module <> moduleName

  WITH
    m,
    target.module AS targetModuleName,
    sum(CASE WHEN coalesce(rel.resolution_status, "unknown") = "unresolved" THEN 1 ELSE 0 END) AS unresolvedDeclarationCount,
    sum(CASE WHEN coalesce(rel.resolution_status, "unknown") = "ambiguous" THEN 1 ELSE 0 END) AS ambiguousDeclarationCount,
    sum(CASE WHEN coalesce(rel.resolution_status, "unknown") = "unknown" THEN 1 ELSE 0 END) AS unknownDeclarationCount,
    count(DISTINCT source.name) AS sourceDeclarationCount,
    count(rel) AS dependencyRelationshipCount

  MERGE (targetModule:LeanModule {name: targetModuleName})
  SET targetModule:FormalLanguageEntity
  ON CREATE SET
    targetModule.is_external = true

  MERGE (m)-[importRelationship:IMPORTS_FROM]->(targetModule)
  SET
    importRelationship.resolution_status =
      CASE
        WHEN coalesce(targetModule.is_external, false) = true
        THEN "dangling"
        ELSE "resolved"
      END,
    importRelationship.dependency_count = dependencyRelationshipCount,
    importRelationship.source_declaration_count = sourceDeclarationCount,
    importRelationship.unresolved_declaration_count = unresolvedDeclarationCount,
    importRelationship.ambiguous_declaration_count = ambiguousDeclarationCount,
    importRelationship.unknown_declaration_count = unknownDeclarationCount

  RETURN count(importRelationship) AS importRelationshipsForModule
} IN TRANSACTIONS OF 1 ROWS

RETURN
  count(importRelationshipsForModule) AS modules_projected,
  coalesce(sum(importRelationshipsForModule), 0) AS import_relationships_added_or_updated;
