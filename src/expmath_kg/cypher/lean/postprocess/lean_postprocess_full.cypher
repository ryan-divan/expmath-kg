// Lean KG post-processing Cypher script

// Resolves ExternalDeclaration placeholders to LeanDeclaration nodes after all files are ingested.
// Uses APOC batching to avoid one huge transaction.
CALL apoc.periodic.iterate(
  '
  MATCH (src:LeanDeclaration)-[oldRel:DEPENDS_ON]->(ext:ExternalDeclaration)
  WHERE ext.module IS NOT NULL
    AND ext.module <> "__unknown_module__"
  RETURN
    elementId(src) AS srcElementId,
    elementId(oldRel) AS oldRelElementId,
    elementId(ext) AS extElementId,
    ext.name AS extName,
    ext.module AS extModule
  ',
  '
  MATCH (src)
  WHERE elementId(src) = srcElementId

  MATCH ()-[oldRel]->()
  WHERE elementId(oldRel) = oldRelElementId

  MATCH (ext)
  WHERE elementId(ext) = extElementId

  OPTIONAL MATCH (dst:LeanDeclaration)
  WHERE dst.name = extName
    AND dst.module = extModule

  WITH src,
       oldRel,
       [x IN collect(DISTINCT dst) WHERE x IS NOT NULL] AS candidates

  WHERE size(candidates) = 1

  WITH src,
       oldRel,
       candidates[0] AS dst,
       properties(oldRel) AS oldProps

  MERGE (src)-[newRel:DEPENDS_ON]->(dst)
  SET newRel += oldProps,
      newRel.resolution_status = "resolved",
      newRel.recovered_from_external = true

  WITH src, oldRel
  DELETE oldRel

  WITH DISTINCT src.module AS sourceModuleName
  MATCH (srcModule:LeanModule {name: sourceModuleName})
  SET srcModule.imports_resolved = false
  ',
  {batchSize: 1000, parallel: false}
)
YIELD batches AS resolve_batches,
      total AS dangling_dependencies_examined,
      failedBatches AS resolve_failed_batches,
      failedOperations AS resolve_failed_operations,
      errorMessages AS resolve_error_messages

WITH resolve_batches,
     dangling_dependencies_examined,
     resolve_failed_batches,
     resolve_failed_operations,
     resolve_error_messages

// Deletes ExternalDeclaration nodes with no incoming DEPENDS_ON edges.
// Uses APOC batching to avoid collect(...)/FOREACH over the whole graph.
CALL apoc.periodic.iterate(
  '
  MATCH (ext:ExternalDeclaration)
  WHERE NOT EXISTS {
    MATCH (:LeanDeclaration)-[:DEPENDS_ON]->(ext)
  }
  RETURN elementId(ext) AS extElementId
  ',
  '
  MATCH (ext)
  WHERE elementId(ext) = extElementId
  DETACH DELETE ext
  ',
  {batchSize: 1000, parallel: false}
)
YIELD batches AS cleanup_batches,
      total AS external_declarations_deleted,
      failedBatches AS cleanup_failed_batches,
      failedOperations AS cleanup_failed_operations,
      errorMessages AS cleanup_error_messages

WITH resolve_batches,
     dangling_dependencies_examined,
     resolve_failed_batches,
     resolve_failed_operations,
     resolve_error_messages,
     cleanup_batches,
     external_declarations_deleted,
     cleanup_failed_batches,
     cleanup_failed_operations,
     cleanup_error_messages

// Clears previous IMPORTS_FROM before rebuilding them.
// This prevents stale module-level edges after re-ingesting declarations/dependencies.
CALL apoc.periodic.iterate(
  '
  MATCH (m:LeanModule)
  WHERE coalesce(m.is_external, false) = false
    AND coalesce(m.imports_resolved, false) = false
  MATCH (m)-[r:IMPORTS_FROM]->(:LeanModule)
  RETURN elementId(r) AS relElementId
  ',
  '
  MATCH ()-[r]->()
  WHERE elementId(r) = relElementId
  DELETE r
  ',
  {batchSize: 5000, parallel: false}
)
YIELD batches AS clear_imports_batches,
      total AS import_relationships_deleted,
      failedBatches AS clear_imports_failed_batches,
      failedOperations AS clear_imports_failed_operations,
      errorMessages AS clear_imports_error_messages

WITH resolve_batches,
     dangling_dependencies_examined,
     resolve_failed_batches,
     resolve_failed_operations,
     resolve_error_messages,
     cleanup_batches,
     external_declarations_deleted,
     cleanup_failed_batches,
     cleanup_failed_operations,
     cleanup_error_messages,
     clear_imports_batches,
     import_relationships_deleted,
     clear_imports_failed_batches,
     clear_imports_failed_operations,
     clear_imports_error_messages

// Rebuilds module-level IMPORTS_FROM edges from declaration-level DEPENDS_ON edges.
CALL apoc.periodic.iterate(
  '
  MATCH (m:LeanModule)
  WHERE coalesce(m.is_external, false) = false
    AND coalesce(m.imports_resolved, false) = false
  RETURN m.name AS moduleName
  ',
  '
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
  ON CREATE SET
    targetModule.is_external = true
  SET targetModule:FormalLanguageEntity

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
  ',
  {batchSize: 1, parallel: false}
)
YIELD batches AS rebuild_imports_batches,
      total AS modules_projected,
      failedBatches AS rebuild_imports_failed_batches,
      failedOperations AS rebuild_imports_failed_operations,
      errorMessages AS rebuild_imports_error_messages

WITH resolve_batches,
     dangling_dependencies_examined,
     resolve_failed_batches,
     resolve_failed_operations,
     resolve_error_messages,
     cleanup_batches,
     external_declarations_deleted,
     cleanup_failed_batches,
     cleanup_failed_operations,
     cleanup_error_messages,
     clear_imports_batches,
     import_relationships_deleted,
     clear_imports_failed_batches,
     clear_imports_failed_operations,
     clear_imports_error_messages,
     rebuild_imports_batches,
     modules_projected,
     rebuild_imports_failed_batches,
     rebuild_imports_failed_operations,
     rebuild_imports_error_messages

// Marks LeanModule nodes as having their imports resolved after rebuilding IMPORTS_FROM edges.
CALL apoc.periodic.iterate(
  '
  MATCH (m:LeanModule)
  WHERE coalesce(m.is_external, false) = false
    AND coalesce(m.imports_resolved, false) = false
  RETURN elementId(m) AS moduleElementId
  ',
  '
  MATCH (m)
  WHERE elementId(m) = moduleElementId
  SET m.imports_resolved = true
  ',
  {batchSize: 1000, parallel: false}
)
YIELD batches AS mark_imports_batches,
      total AS modules_marked_imports_resolved,
      failedBatches AS mark_imports_failed_batches,
      failedOperations AS mark_imports_failed_operations,
      errorMessages AS mark_imports_error_messages

RETURN
  resolve_batches,
  dangling_dependencies_examined,
  resolve_failed_batches,
  resolve_failed_operations,
  resolve_error_messages,

  cleanup_batches,
  external_declarations_deleted,
  cleanup_failed_batches,
  cleanup_failed_operations,
  cleanup_error_messages,

  clear_imports_batches,
  import_relationships_deleted,
  clear_imports_failed_batches,
  clear_imports_failed_operations,
  clear_imports_error_messages,

  rebuild_imports_batches,
  modules_projected,
  rebuild_imports_failed_batches,
  rebuild_imports_failed_operations,
  rebuild_imports_error_messages,

  mark_imports_batches,
  modules_marked_imports_resolved,
  mark_imports_failed_batches,
  mark_imports_failed_operations,
  mark_imports_error_messages;