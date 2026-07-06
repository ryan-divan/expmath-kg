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

// Create current module node from metadata
MERGE (m:LeanModule {name: moduleName})
SET m:FormalLanguageEntity
SET
  m.is_external = false,
  m.source_file = doc.metadata.source_file,
  m.source_file_relative = doc.metadata.source_file_relative,
  m.lean_version = doc.metadata.lean_version,
  m.schema_version = doc.metadata.schema_version,
  m.project_git_commit = doc.metadata.project_git_commit,
  m.command_count = doc.summary.command_count,
  m.declaration_count = doc.summary.declaration_count,
  m.tactic_count = doc.summary.tactic_count,
  m.error_count = doc.summary.error_count,
  m.imports_resolved = false

// Create nodes for LeanCommand objects with tactic information

CALL (doc, m, moduleName) {
  UNWIND coalesce(doc.commands, []) AS c

  WITH doc, m, moduleName, c,
       moduleName + "::" + c.id AS commandId

  MERGE (cmd:LeanCommand {id: commandId})
  SET cmd:FormalLanguageEntity
  SET
    cmd.local_id = c.id,
    cmd.module = moduleName,
    cmd.index = c.index,
    cmd.kind = c.kind,
    cmd.initialGoalId = c.initialGoalId,

    cmd.start_line = c.range.start.line,
    cmd.start_column = c.range.start.column,
    cmd.start_byte_offset = c.range.start.byte_offset,
    cmd.stop_line = c.range.stop.line,
    cmd.stop_column = c.range.stop.column,
    cmd.stop_byte_offset = c.range.stop.byte_offset,

    cmd.declaration_count = size(coalesce(c.declarations, [])),
    cmd.message_count = size(coalesce(c.messages, [])),

    // TODO: store the number of times each type of tactic is used, for downstream analysis / conceptual tactic nodes

    // Note: tactics are not stored as nodes, merely summary statistics
    // Overall tactic count
    cmd.tactic_count = size(coalesce(c.tactics, [])),

    // User-facing tactic count
    cmd.user_tactic_count =
      size([t IN coalesce(c.tactics, [])
            WHERE coalesce(t.is_user_facing, false) = true]),

    // Non-wrapper tactic count
    cmd.non_wrapper_tactic_count =
      size([t IN coalesce(c.tactics, [])
            WHERE coalesce(t.is_wrapper, false) = false]),

    // Full set of tactic syntax kinds, including wrappers.
    cmd.tactic_kinds =
      coll.distinct(
        [t IN coalesce(c.tactics, [])
         WHERE coalesce(t.syntax_kind, t.syntaxRec.kind, t.elaborator) IS NOT NULL
         | toString(coalesce(t.syntax_kind, t.syntaxRec.kind, t.elaborator))]
      ),

    // User-facing tactic kinds.
    cmd.user_tactic_kinds =
      coll.distinct(
        [t IN coalesce(c.tactics, [])
         WHERE coalesce(t.is_user_facing, false) = true
           AND coalesce(t.syntax_kind, t.syntaxRec.kind, t.elaborator) IS NOT NULL
         | toString(coalesce(t.syntax_kind, t.syntaxRec.kind, t.elaborator))]
      ),

    cmd.tactic_roles =
      coll.distinct(
        [t IN coalesce(c.tactics, [])
         WHERE t.role IS NOT NULL
         | toString(t.role)]
      ),

    cmd.tactic_elaborators =
      coll.distinct(
        [t IN coalesce(c.tactics, [])
         WHERE t.elaborator IS NOT NULL
         | toString(t.elaborator)]
      )

  MERGE (m)-[rel:CONTAINS]->(cmd)

  RETURN count(cmd) AS command_nodes
}

// Return summary of the operations
RETURN
  moduleName,
  command_nodes;