// Relabel LaTeX nodes based on their kind property and then by environment subkind

CALL () {
  MATCH (n:Entity)
  WHERE n.kind IS NOT NULL
  WITH n, string.join([x IN split(n.kind, "_") | apoc.text.capitalize(x)], "") AS labelName
  SET n:$(labelName)
  REMOVE n:Entity
  RETURN count(n) AS relabeledByKind
}
CALL () {
  MATCH (n:Environment)
  WHERE n.subkind IS NOT NULL
  WITH n, string.join(
    [x IN split(replace(n.subkind, "*", ""), "_") | apoc.text.capitalize(x)],
    ""
  ) AS labelName
  SET n:$(labelName)
  REMOVE n:Environment
  RETURN count(n) AS relabeledBySubkind
}
RETURN relabeledByKind, relabeledBySubkind