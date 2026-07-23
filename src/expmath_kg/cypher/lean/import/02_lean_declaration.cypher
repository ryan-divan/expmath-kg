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
UNWIND coalesce(doc.commands, []) AS c

WITH doc, moduleName, c,
     moduleName + "::" + c.id AS commandId

UNWIND coalesce(c.declarations, []) AS d

WITH doc, moduleName, c, d, commandId,
     moduleName + "::" + d.id AS declarationId

CALL (moduleName, c, d, commandId, declarationId) {
  MATCH (m:LeanModule {name: moduleName})

  MATCH (cmd:LeanCommand {id: commandId})

  MERGE (decl:LeanDeclaration {id: declarationId})
  SET decl:FormalLanguageEntity
  SET
    decl.local_id = d.id,
    decl.name = d.name,
    decl.kind = d.kind,
    decl.module = moduleName,
    decl.doc_string = d.doc_string,
    decl.type_syntax =
      CASE
        WHEN d.type_syntax IS NULL THEN null
        ELSE apoc.convert.toJson(d.type_syntax)
      END,

    // fully qualified name, including module prefix if not already present
    decl.fqname =
      CASE
        WHEN d.name IS NULL THEN null
        WHEN toString(d.name) STARTS WITH moduleName + "." THEN toString(d.name)
        ELSE moduleName + "." + toString(d.name)
      END,

    decl.command_id = cmd.id,
    decl.command_local_id = c.id,
    decl.command_index = c.index,
    decl.command_kind = c.kind,

    decl.is_generated = coalesce(d.is_generated, false),

    decl.level_params =
      [x IN coalesce(d.level_params, [])
       WHERE x IS NOT NULL
       | toString(x)],

    decl.dependency_count = size(coalesce(d.dependency_refs, [])) + size(coalesce(d.proof_dependency_refs, [])),
    decl.content = d.source,
    decl.statement = coalesce(d.statement, d.source),
    decl.proof = d.proof,

    // Approximate declaration range by containing command range.
    decl.start_line = c.range.start.line,
    decl.start_column = c.range.start.column,
    decl.start_byte_offset = c.range.start.byte_offset,
    decl.stop_line = c.range.stop.line,
    decl.stop_column = c.range.stop.column,
    decl.stop_byte_offset = c.range.stop.byte_offset,

    // TODO: store the number of times each type of tactic is used, for downstream analysis / conceptual tactic nodes

    // Tactic sets for this declaration, still without creating tactic nodes.
    decl.tactic_count =
      size([t IN coalesce(c.tactics, [])
            WHERE t.declaration_name = d.name]),

    decl.user_tactic_count =
      size([t IN coalesce(c.tactics, [])
            WHERE t.declaration_name = d.name
              AND coalesce(t.is_user_facing, false) = true]),

    decl.tactic_kinds =
      coll.distinct(
        [t IN coalesce(c.tactics, [])
         WHERE t.declaration_name = d.name
           AND coalesce(t.syntax_kind, t.syntaxRec.kind, t.elaborator) IS NOT NULL
         | toString(coalesce(t.syntax_kind, t.syntaxRec.kind, t.elaborator))]
      ),

    decl.user_tactic_kinds =
      coll.distinct(
        [t IN coalesce(c.tactics, [])
         WHERE t.declaration_name = d.name
           AND coalesce(t.is_user_facing, false) = true
           AND coalesce(t.syntax_kind, t.syntaxRec.kind, t.elaborator) IS NOT NULL
         | toString(coalesce(t.syntax_kind, t.syntaxRec.kind, t.elaborator))]
      ),

    decl.tactic_elaborators =
      coll.distinct(
        [t IN coalesce(c.tactics, [])
         WHERE t.declaration_name = d.name
           AND t.elaborator IS NOT NULL
         | toString(t.elaborator)]
      )

  MERGE (m)-[moduleRel:CONTAINS]->(decl)

  MERGE (cmd)-[declRel:DECLARES]->(decl)

  RETURN 1 AS declaration_node
} IN TRANSACTIONS OF 25 ROWS

// Return summary of the operations
RETURN
  moduleName,
  count(declaration_node) AS declaration_nodes;
