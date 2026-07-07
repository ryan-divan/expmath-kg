// Query parameters:
// 
// :param doc => parsed JSON object from lean-kg

WITH $doc AS doc
WITH doc,
     coalesce(
       doc.metadata.module_name,
       doc.metadata.module,
       doc.module_name,
       "__unknown_module__"
     ) AS moduleName

// Create nodes for LeanDeclaration objects 
CALL (doc, moduleName) {
  UNWIND coalesce(doc.commands, []) AS c

  UNWIND coalesce(c.declarations, []) AS d

  WITH doc, moduleName, c, d,
       moduleName + "::" + d.id AS declarationId

  MERGE (decl:LeanDeclaration {id: declarationId})
  SET decl:FormalLanguageEntity
  SET
    decl.local_id = d.id,
    decl.name = d.name,
    decl.kind = d.kind,
    decl.module = moduleName,

    // fully qualified name, including module prefix if not already present
    decl.fqname =
      CASE
        WHEN d.name IS NULL THEN null
        WHEN toString(d.name) STARTS WITH moduleName + "." THEN toString(d.name)
        ELSE moduleName + "." + toString(d.name)
      END,

    decl.command_local_id = c.id,
    decl.command_index = c.index,
    decl.command_kind = c.kind,

    decl.is_generated = coalesce(d.is_generated, false),

    decl.dependencies =
      [x IN coalesce(d.dependencies, [])
       WHERE x IS NOT NULL
       | toString(x)],

    decl.dependency_count = size(coalesce(d.dependency_refs, [])),
    decl.type_pretty = d.type_pretty,

    // Approximate declaration range by containing command range.
    decl.start_line = c.range.start.line,
    decl.start_column = c.range.start.column,
    decl.start_byte_offset = c.range.start.byte_offset,
    decl.stop_line = c.range.stop.line,
    decl.stop_column = c.range.stop.column,
    decl.stop_byte_offset = c.range.stop.byte_offset

  RETURN count(decl) AS declaration_nodes
}

RETURN
  declaration_nodes;