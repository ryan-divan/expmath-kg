// Query parameters:
//
// :param doc => parsed JSON object from latex-kg, built from a latex-dump-merge
//               bundle of several source files (in processing order)
// :param keepKinds => list of entity kinds to be preserved by the KG
// :param texByNs => map of {entity-id-namespace-prefix: [source lines]}, one
//                    entry per merged input file
// :param provenance => list of per-file provenance objects, in the same
//                       order the files were merged (provenance[0] is the
//                       root/entry file)

WITH $doc AS doc, $keepKinds AS keepKinds, coalesce($texByNs, {}) as texByNs, $provenance as provenance

// Unwind all raw entities from the document
CALL (doc) {
  UNWIND doc.entities AS entity
  MERGE (e:RawEntity {id: entity.id})
  SET e += entity
}

// Extract all containment relations
CALL (doc) {
  UNWIND [r IN doc.relations WHERE r.kind = "contains"] AS r
  OPTIONAL MATCH (parent:RawEntity {id: r.`from`})
  OPTIONAL MATCH (child:RawEntity {id: r.`to`})
  WITH r, parent, child
  WHERE parent IS NOT NULL AND child IS NOT NULL
  MERGE (parent)-[:RAW_CONTAINS]->(child)
  RETURN count(*) AS raw_contains_edges
}

CALL (doc) {
  UNWIND [r IN doc.relations WHERE r.kind = "contains"] AS r
  OPTIONAL MATCH (parent:RawEntity {id: r.`from`})
  OPTIONAL MATCH (child:RawEntity {id: r.`to`})
  WITH r WHERE parent IS NULL OR child IS NULL
  RETURN count(r) AS raw_contains_edges_skipped
}

// Filter nodes to keep only those specified in keepKinds
CALL (doc, keepKinds, texByNs) {
  UNWIND doc.entities AS e
  WITH e, keepKinds, texByNs
  WHERE e.kind IN keepKinds

  // Each entity's id is namespaced "<file-ns>:<local-id>" - use that prefix
  // to find the source lines for the file this entity actually came from.
  WITH e,
       coalesce(texByNs[split(e.id, ":")[0]], []) AS tex,
       CASE WHEN e.start IS NULL THEN null ELSE e.start[0] END AS sl,
       CASE WHEN e.start IS NULL THEN null ELSE e.start[1] END AS sc,
       CASE WHEN e.end IS NULL THEN null ELSE e.end[0] END AS el,
       CASE WHEN e.end IS NULL THEN null ELSE e.end[1] END AS ec

  WITH e,
       sl, sc, el, ec,
       CASE
         WHEN sl IS NULL
           OR sc IS NULL
           OR el IS NULL
           OR ec IS NULL
           OR sl < 0
           OR el < sl
           OR el >= size(tex)
         THEN null

         WHEN sl = el
         THEN substring(tex[sl], sc, ec - sc)

         WHEN el = sl + 1
         THEN substring(tex[sl], sc)
              + "\n"
              + substring(tex[el], 0, ec)

         ELSE substring(tex[sl], sc)
              + "\n"
              + string.join(tex[(sl + 1)..el], "\n")
              + "\n"
              + substring(tex[el], 0, ec)
       END AS source_tex

  MERGE (n:Entity {id: e.id})
  SET n:NaturalLanguageEntity
  SET n += e
  // Content field to be set downstream
  SET n.content = source_tex
  RETURN count(n) AS final_nodes
}

// Imbue the (single, merged-project) document node with provenance
// information for every file that went into the bundle. The root file's
// values are surfaced as flat properties for convenience; the full ordered
// list is preserved as JSON so no per-file provenance is lost.
CALL (provenance) {
  OPTIONAL MATCH (docNode:Entity) WHERE docNode.kind = "document"
  WITH docNode, provenance
  WHERE docNode IS NOT NULL
  SET docNode.input        = provenance[0].input,
      docNode.filename     = provenance[0].filename,
      docNode.hash         = provenance[0].hash,
      docNode.hash_algo    = provenance[0].hash_algo,
      docNode.read_at      = provenance[0].read_at,
      docNode.tool_name    = provenance[0].tool.name,
      docNode.tool_version = provenance[0].tool.version,
      docNode.inputs       = apoc.convert.toJson(provenance)
  RETURN count(docNode) AS updated
}

// Finds Lean references in the LaTeX source and stores them in the `lean_refs` property of the corresponding Entity nodes
CALL (doc, keepKinds) {
  MATCH (srcRaw:RawEntity)
  WHERE srcRaw.subkind = "lean"
  WITH srcRaw, keepKinds, coalesce(srcRaw.content, "") AS content

  // Find closest kept ancestor of the source raw entity (may not exist)
  CALL (srcRaw, keepKinds) {
    OPTIONAL MATCH p = (srcKept:RawEntity)-[:RAW_CONTAINS*0..]->(srcRaw)
    WHERE srcKept.kind IN keepKinds
    WITH srcKept, length(p) AS dist
    ORDER BY dist ASC
    RETURN srcKept
    LIMIT 1
  }

  WITH srcRaw, srcKept, content
  WHERE srcKept IS NOT NULL

  WITH srcRaw,
       srcKept,
       content,
       srcKept.id <> srcRaw.id AS source_lifted

  OPTIONAL MATCH (src:Entity {id: srcKept.id})
  WITH srcRaw, srcKept, content, src
  WHERE src IS NOT NULL

  // handles input of the form lean{MeasureTheory.Integrable}, lean{foo, bar}, etc.
  WITH src,
       content,
       [x IN apoc.text.regexGroups(
         content,
         "\\\\lean\\s*\\{([^}]*)\\}"
       ) | x[1]] AS groups

  WITH src,
       CASE
         WHEN size(groups) > 0 THEN groups
         ELSE [content]
       END AS groups

  WITH src,
       reduce(acc = [], group IN groups |
         acc + [u IN split(group, ",") | trim(u)]
       ) AS rawLeanRefs

  WITH src,
       coll.distinct(
         [u IN rawLeanRefs
          WHERE u IS NOT NULL
            AND u <> ""
            AND u <> "lean"
          | u]
       ) AS leanRefs

  SET src.lean_refs = coll.distinct(coalesce(src.lean_refs, []) + leanRefs)

  RETURN count(src) AS lean_refs_extracted
}

// Finds uses references in the LaTeX source and stores them in the `uses` property of the corresponding Entity nodes
CALL (doc, keepKinds) {
  MATCH (srcRaw:RawEntity)
  WHERE srcRaw.subkind = "uses"
  WITH srcRaw, keepKinds, coalesce(srcRaw.content, "") AS content

  // Find closest kept ancestor of the source raw entity
  CALL (srcRaw, keepKinds) {
    MATCH p = (srcKept:RawEntity)-[:RAW_CONTAINS*0..]->(srcRaw)
    WHERE srcKept.kind IN keepKinds
    WITH srcKept, length(p) AS dist
    ORDER BY dist ASC
    RETURN srcKept
    LIMIT 1
  }

  WITH srcRaw,
       srcKept,
       content,
       srcKept.id <> srcRaw.id AS source_lifted

  MATCH (src:Entity {id: srcKept.id})

  // handles input of the form uses{Hardy-Littlewood}, uses{foo, bar}, etc.
  WITH src,
       content,
       [x IN apoc.text.regexGroups(
         content,
         "\\\\uses\\s*\\{([^}]*)\\}"
       ) | x[1]] AS groups

  WITH src,
       CASE
         WHEN size(groups) > 0 THEN groups
         ELSE [content]
       END AS groups

  WITH src,
       reduce(acc = [], group IN groups |
         acc + [u IN split(group, ",") | trim(u)]
       ) AS rawUses

  WITH src,
       coll.distinct(
         [u IN rawUses
          WHERE u IS NOT NULL
            AND u <> ""
            AND u <> "uses"
          | u]
       ) AS uses

  SET src.uses = coll.distinct(coalesce(src.uses, []) + uses)

  RETURN count(src) AS uses_extracted
}

// Creates CONTAINS edges between the filtered nodes
CALL (keepKinds) {
  // Find all paths of RAW_CONTAINS edges between kept nodes
  MATCH p = (parentRaw:RawEntity)-[:RAW_CONTAINS*1..]->(childRaw:RawEntity)
  WHERE parentRaw.kind IN keepKinds
    AND childRaw.kind IN keepKinds
    AND NONE(x IN nodes(p)[1..-1] WHERE x.kind IN keepKinds)

  OPTIONAL MATCH (parent:Entity {id: parentRaw.id})
  OPTIONAL MATCH (child:Entity {id: childRaw.id})
  WITH parent, child
  WHERE parent IS NOT NULL AND child IS NOT NULL

  MERGE (parent)-[:CONTAINS]->(child)
  RETURN count(*) AS final_contains_edges
}

// Lift REFERS_TO edges from raw entities to filtered entities
CALL (doc, keepKinds) {
  UNWIND [r IN doc.relations WHERE r.kind = "refers_to"] AS r

  OPTIONAL MATCH (srcRaw:RawEntity {id: r.`from`})
  OPTIONAL MATCH (dstRaw:RawEntity {id: r.`to`})
  WITH r, srcRaw, dstRaw
  WHERE srcRaw IS NOT NULL AND dstRaw IS NOT NULL

  // Finds the closest kept ancestor of the source and target raw entities
  CALL (srcRaw, keepKinds) {
    OPTIONAL MATCH p = (srcKept:RawEntity)-[:RAW_CONTAINS*0..]->(srcRaw)
    WHERE srcKept.kind IN keepKinds
    WITH srcKept, length(p) AS dist
    ORDER BY dist ASC
    RETURN srcKept
    LIMIT 1
  }

  CALL (dstRaw, keepKinds) {
    OPTIONAL MATCH p = (dstKept:RawEntity)-[:RAW_CONTAINS*0..]->(dstRaw)
    WHERE dstKept.kind IN keepKinds
    WITH dstKept, length(p) AS dist
    ORDER BY dist ASC
    RETURN dstKept
    LIMIT 1
  }

  WITH r, srcRaw, dstRaw, srcKept, dstKept
  WHERE srcKept IS NOT NULL AND dstKept IS NOT NULL

  WITH r, srcRaw, dstRaw, srcKept, dstKept,
    srcKept.id <> srcRaw.id AS source_lifted,
    dstKept.id <> dstRaw.id AS target_lifted
  WITH r, srcRaw, dstRaw, srcKept, dstKept,
    source_lifted,
    target_lifted,
    source_lifted OR target_lifted AS was_lifted

  OPTIONAL MATCH (src:Entity {id: srcKept.id})
  OPTIONAL MATCH (dst:Entity {id: dstKept.id})
  WITH r, srcRaw, dstRaw, source_lifted, target_lifted, was_lifted, src, dst
  WHERE src IS NOT NULL AND dst IS NOT NULL

  CALL apoc.merge.relationship(
    src,
    "REFERS_TO",
    {
      original_from: r.`from`,
      original_to: r.`to`
    },
    {
      was_lifted: was_lifted,
      source_lifted: source_lifted,
      target_lifted: target_lifted,
      original_source_kind: srcRaw.kind,
      original_target_kind: dstRaw.kind,
      original_source_content: srcRaw.content,
      original_target_content: dstRaw.content
    },
    dst,
    {}
  ) YIELD rel

  RETURN count(rel) AS lifted_refers_to_edges
}

CALL (doc, keepKinds) {
  UNWIND [r IN doc.relations WHERE r.kind = "refers_to"] AS r
  OPTIONAL MATCH (srcRaw:RawEntity {id: r.`from`})
  OPTIONAL MATCH (dstRaw:RawEntity {id: r.`to`})
  WITH r WHERE srcRaw IS NULL OR dstRaw IS NULL
  RETURN count(r) AS refers_to_edges_skipped_missing_raw
}

// Preserves dangling references
CALL (doc, keepKinds) {
  UNWIND coalesce(doc.dangling_refs, []) AS d

  OPTIONAL MATCH (srcRaw:RawEntity {id: d.`from`})
  WITH d, srcRaw
  WHERE srcRaw IS NOT NULL

  CALL (srcRaw, keepKinds) {
    OPTIONAL MATCH p = (srcKept:RawEntity)-[:RAW_CONTAINS*0..]->(srcRaw)
    WHERE srcKept.kind IN keepKinds
    WITH srcKept, length(p) AS dist
    ORDER BY dist ASC
    RETURN srcKept
    LIMIT 1
  }

  WITH d, srcRaw, srcKept
  WHERE srcKept IS NOT NULL

  OPTIONAL MATCH (src:Entity {id: srcKept.id})
  WITH d, srcRaw, srcKept, src
  WHERE src IS NOT NULL

  // Create a node for the unresolved label
  MERGE (u:UnresolvedLabel {label: d.label})
  SET u:NaturalLanguageEntity

  WITH d, src, u, srcRaw, srcKept,
       srcKept.id <> srcRaw.id AS source_lifted

  MERGE (src)-[rel:UNRESOLVED_REFERS_TO {
    original_from: d.`from`,
    label: d.label
  }]->(u)

  SET rel.source_lifted = source_lifted,
      rel.was_lifted = source_lifted,
      rel.original_source_kind = srcRaw.kind,
      rel.original_source_content = srcRaw.content

  RETURN count(rel) AS unresolved_refs_imported
}

// Resolves dangling references to existing nodes if possible
CALL (doc) {
  MATCH (src:Entity)-[ur:UNRESOLVED_REFERS_TO]->(u:UnresolvedLabel)

  MATCH (dst:Entity)
  WHERE u.label IN coalesce(dst.labels, [])

  WITH src,
       ur,
       u,
       collect(DISTINCT dst) AS candidates

  // Only resolve labels with exactly one target.
  // If multiple entities have the same label, leave it unresolved.
  WHERE size(candidates) = 1

  WITH src,
       ur,
       u,
       candidates[0] AS dst,
       properties(ur) AS oldProps

  MERGE (src)-[rr:REFERS_TO {
    original_from: oldProps.original_from,
    original_to: dst.id,
    unresolved_label: u.label,
    recovered_from_unresolved: true
  }]->(dst)

  SET rr.was_lifted = coalesce(oldProps.was_lifted, false),
      rr.source_lifted = coalesce(oldProps.source_lifted, false),
      rr.target_lifted = false,
      rr.recovered_from_unresolved = true,
      rr.resolved_by = "Entity.labels",
      rr.resolved_label = u.label,
      rr.resolved_to = dst.id,
      rr.original_source_kind = oldProps.original_source_kind,
      rr.original_source_content = oldProps.original_source_content,
      rr.resolution_status = "resolved"

  DELETE ur

  RETURN count(rr) AS unresolved_refs_resolved
}

// Remove UnresolvedLabel nodes that no longer have pending unresolved refs
CALL (doc) {
  MATCH (u:UnresolvedLabel)
  WHERE NOT EXISTS {
    MATCH (:Entity)-[:UNRESOLVED_REFERS_TO]->(u)
  }
  WITH collect(u) AS unused
  FOREACH (u IN unused | DETACH DELETE u)
  RETURN size(unused) AS unresolved_label_nodes_deleted
}

// Remove unfiltered nodes and their edges
CALL (doc) {
  UNWIND doc.entities AS e
  OPTIONAL MATCH (raw:RawEntity {id: e.id})
  WITH raw WHERE raw IS NOT NULL
  DETACH DELETE raw
  RETURN count(raw) AS raw_entities_deleted
}

// Return summary of the operations, including diagnostics on skipped/dangling data
RETURN
  final_nodes,
  final_contains_edges,
  lifted_refers_to_edges,
  refers_to_edges_skipped_missing_raw,
  lean_refs_extracted,
  unresolved_refs_imported,
  unresolved_refs_resolved,
  unresolved_label_nodes_deleted,
  raw_contains_edges,
  raw_contains_edges_skipped;
