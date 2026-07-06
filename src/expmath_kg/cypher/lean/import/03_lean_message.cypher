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

// Return summary of the operations
RETURN
  moduleName,
  message_nodes;
