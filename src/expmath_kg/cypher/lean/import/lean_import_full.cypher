// Query parameters:
// 
// :param doc => parsed JSON object from lean-kg
// :param keepKinds => list of entity kinds to be preserved by the KG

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

// Create nodes for LeanDeclaration objects 
CALL (doc, m, moduleName) {
  UNWIND coalesce(doc.commands, []) AS c

  WITH doc, m, moduleName, c,
       moduleName + "::" + c.id AS commandId

  MATCH (cmd:LeanCommand {id: commandId})

  UNWIND coalesce(c.declarations, []) AS d

  WITH doc, m, moduleName, c, cmd, d,
       moduleName + "::" + d.id AS declarationId

  MERGE (decl:LeanDeclaration {id: declarationId})
  SET decl:FormalLanguageEntity
  SET
    decl.local_id = d.id,
    decl.name = d.name,
    decl.kind = d.kind,
    decl.module = moduleName,
    decl.doc_string = d.doc_string,
    // The extractor no longer emits type_syntax or type_pretty; it emits typeFull
    // (Meta.ppExpr with pp.notation := false) under LeanFinder's own field name.
    // Property kept snake_case to match its siblings (doc_string, local_id, ...).
    decl.type_full = d.typeFull,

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

    // Both halves. `d.dependencies` are the constants in the declaration's TYPE;
    // `d.proof_dependencies` are those in its VALUE. They overlap on common
    // constants (Nat, LE.le, instances), so the union is de-duplicated.
    decl.dependencies =
      coll.distinct(
        [x IN coalesce(d.dependencies, []) + coalesce(d.proof_dependencies, [])
         WHERE x IS NOT NULL
         | toString(x)]),

    // Kept separately so callers that need one half are not forced to re-derive it.
    decl.statement_dependencies =
      [x IN coalesce(d.dependencies, [])
       WHERE x IS NOT NULL
       | toString(x)],

    decl.proof_dependencies =
      [x IN coalesce(d.proof_dependencies, [])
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

  RETURN count(decl) AS declaration_nodes
}


// create LeanMessage nodes for each command message, and link them to their parent LeanCommand
CALL (doc, moduleName) {
  UNWIND coalesce(doc.commands, []) AS c

  WITH doc, moduleName, c,
       moduleName + "::" + c.id AS commandId

  MATCH (cmd:LeanCommand {id: commandId})

  WITH moduleName, c, cmd, coalesce(c.messages, []) AS msgs

  // Unwind the messages array, creating a LeanMessage node for each message
  UNWIND CASE
    WHEN size(msgs) = 0 THEN []
    ELSE range(0, size(msgs) - 1)
  END AS i

  WITH moduleName, c, cmd, i, msgs[i] AS msg

  MERGE (lm:LeanMessage {id: moduleName + "::" + c.id + ":msg:" + toString(i)})
  SET lm:FormalLanguageEntity
  SET
    lm.module = moduleName,
    lm.command_id = cmd.id,
    lm.command_local_id = c.id,
    lm.index = i,
    lm.severity = coalesce(msg.severity, msg.level, msg.kind),
    lm.text =
      CASE
        WHEN msg.message IS NOT NULL THEN toString(msg.message)
        WHEN msg.text IS NOT NULL THEN toString(msg.text)
        WHEN msg.data IS NOT NULL THEN toString(msg.data)
        ELSE null
      END

  MERGE (cmd)-[:HAS_MESSAGE]->(lm)

  RETURN count(lm) AS message_nodes
}

// Resolve existing dependency references between LeanDeclaration nodes
CALL (doc, moduleName) {
  UNWIND coalesce(doc.commands, []) AS c
  UNWIND coalesce(c.declarations, []) AS d

  WITH doc, moduleName, c, d,
       moduleName + "::" + d.id AS sourceDeclarationId

  MATCH (src:LeanDeclaration {id: sourceDeclarationId})

  UNWIND coalesce(d.dependency_refs, []) AS ref

  WITH src,
       ref,
       moduleName,
       toString(ref.name) AS refName,
       CASE
         WHEN ref.module IS NULL OR toString(ref.module) = ""
         THEN moduleName
         ELSE toString(ref.module)
       END AS lookupModule

  WHERE refName IS NOT NULL
    AND refName <> ""

  OPTIONAL MATCH (candidate:LeanDeclaration)
  WHERE candidate.name = refName
    AND candidate.module = lookupModule

  WITH src,
       ref,
       refName,
       lookupModule,
       [x IN collect(DISTINCT candidate) WHERE x IS NOT NULL] AS candidates

  WHERE size(candidates) = 1

  WITH src, ref, refName, lookupModule, candidates[0] AS dst

  MERGE (src)-[rel:DEPENDS_ON]->(dst)

  SET rel.resolution_status = "resolved"

  RETURN count(rel) AS resolved_dependency_edges
}

// Create ExternalDeclaration nodes for dangling references
CALL (doc, moduleName) {
  UNWIND coalesce(doc.commands, []) AS c
  UNWIND coalesce(c.declarations, []) AS d

  WITH doc, moduleName, c, d,
       moduleName + "::" + d.id AS sourceDeclarationId

  MATCH (src:LeanDeclaration {id: sourceDeclarationId})

  UNWIND coalesce(d.dependency_refs, []) AS ref

  WITH src,
       ref,
       moduleName,
       toString(ref.name) AS refName,
       CASE
         WHEN ref.module IS NULL OR toString(ref.module) = ""
         THEN moduleName
         ELSE toString(ref.module)
       END AS lookupModule,
       CASE
         WHEN ref.module IS NULL OR toString(ref.module) = ""
         THEN "__unknown_module__"
         ELSE toString(ref.module)
       END AS placeholderModule

  WHERE refName IS NOT NULL
    AND refName <> ""

  OPTIONAL MATCH (candidate:LeanDeclaration)
  WHERE candidate.name = refName
    AND candidate.module = lookupModule

  WITH src,
       ref,
       refName,
       lookupModule,
       placeholderModule,
       [x IN collect(DISTINCT candidate) WHERE x IS NOT NULL] AS candidates

  WHERE size(candidates) <> 1

  WITH src,
       ref,
       refName,
       lookupModule,
       placeholderModule,
       size(candidates) AS candidateCount

  MERGE (ext:ExternalDeclaration {
    key: placeholderModule + "::" + refName
  })
  SET ext:FormalLanguageEntity
  SET
    ext.name = refName,
    ext.module = placeholderModule,
    ext.lookup_module = lookupModule,
    ext.fqname =
      CASE
        WHEN refName IS NULL THEN null
        WHEN toString(refName) STARTS WITH placeholderModule + "." THEN toString(refName)
        ELSE placeholderModule + "." + toString(refName)
      END,

    ext.is_unresolved = true,
    ext.resolution_status =
      CASE
        WHEN candidateCount = 0 THEN "unresolved"
        ELSE "ambiguous"
      END,
    ext.candidate_count = candidateCount

  CALL (ext, placeholderModule) {
    WITH ext, placeholderModule
    WHERE placeholderModule <> "__unknown_module__"

    MERGE (depModule:LeanModule {name: placeholderModule})
    ON CREATE SET
      depModule.is_external = true

    MERGE (depModule)-[containsRel:CONTAINS]->(ext)

    RETURN count(containsRel) AS external_declaration_module_links_for_row
  }

  MERGE (src)-[rel:DEPENDS_ON]->(ext)

  SET
    rel.resolution_status =
      CASE
        WHEN candidateCount = 0 THEN "unresolved"
        ELSE "ambiguous"
      END

  RETURN
    count(rel) AS unresolved_dependency_edges,
    sum(external_declaration_module_links_for_row) AS external_declaration_module_links
}

// Return summary of the operations
RETURN
  moduleName,
  command_nodes,
  declaration_nodes,
  message_nodes,
  resolved_dependency_edges,
  unresolved_dependency_edges,
  external_declaration_module_links;
