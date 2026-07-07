// Step 1: collect the set of nodes already reachable via FORMALIZES / FORMALIZES_DEPENDENTLY
MATCH (a)-[:FORMALIZES|FORMALIZES_DEPENDENTLY]->(b)
WITH collect(DISTINCT a) + collect(DISTINCT b) AS nodeList
UNWIND nodeList AS n
WITH collect(DISTINCT n) AS nodes

// Step 2: return the original paths, plus DEPENDS_ON paths restricted to that node set
CALL {
  WITH nodes
  MATCH p=(a)-[:FORMALIZES|FORMALIZES_DEPENDENTLY]->(b)
  RETURN p
  UNION ALL
  WITH nodes
  MATCH p=(x)-[:DEPENDS_ON]->(y)
  WHERE x IN nodes AND y IN nodes
  RETURN p
}
RETURN p;
