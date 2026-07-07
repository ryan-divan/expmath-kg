// Lean KG post-processing Cypher script

// Delete ExternalDeclaration nodes which have not been resolved to LeanDeclaration nodes.

MATCH (ext:ExternalDeclaration)
DETACH DELETE ext
