/// Resolve many-to-one FL to NL structures based on the output of an LLM-based agent
/// Take in input from the LLM and ID of the NL node
/// Update subnodes for case 2A and collapse dependencies for case 2B

WITH $input AS input, $NLid as NLid, $FLids as FLids

// Delete FORMALIZES relationships
CALL (NLid, FLids) {
    MATCH (p:NaturalLanguageEntity {id: NLid})<-[r:FORMALIZES]-(f:FormalLanguageEntity)
    WHERE f.id IN FLids
    MERGE (p)<-[:WEAKLY_FORMALIZES]-(f)
    DELETE r
}

// Create subclaim nodes
CALL (input, NLid) {
    UNWIND input.claims AS claims
    MATCH (p:NaturalLanguageEntity {id: NLid})
    MERGE (p)<-[:IS_SUBCLAIM_OF]-(c:Subclaim {name: claims.name})
    ON CREATE SET
        c:NaturalLanguageEntity,
        c.content = claims.content,
        c.dependency_ids = claims.FL_ids
}

// Strongly formalize direct formalizations
CALL (input, NLid) {
    MATCH (p {id: NLid})
    OPTIONAL MATCH (p)<-[:IS_SUBCLAIM_OF]-(c:Subclaim)
    UNWIND c.dependency_ids as deps
    MATCH (n:FormalLanguageEntity {id: deps})
    MERGE (c)<-[:FORMALIZES]-(n)
    WITH p, n
    MATCH (p)<-[r:WEAKLY_FORMALIZES]-(n)
    DELETE r
}

// Attach intermediate FL nodes to subclaims which depend on them via other FL nodes 
// which formalize the NL node
CALL (NLid, FLids) {
    MATCH (p:NaturalLanguageEntity {id: NLid})
    OPTIONAL MATCH (p)<-[:IS_SUBCLAIM_OF]-(allC:Subclaim)
    WITH p, FLids,
         reduce(acc = [], ids IN collect(allC.dependency_ids) | acc + ids) AS dependencyIds
    WITH p, dependencyIds, [x IN FLids WHERE NOT x IN dependencyIds] AS auxIds
    UNWIND auxIds AS auxId
    MATCH (f:FormalLanguageEntity {id: auxId})
    MATCH path = (d:FormalLanguageEntity)-[:DEPENDS_ON*1..]->(f)
    WHERE d.id IN dependencyIds
      AND ALL(n IN nodes(path) WHERE n.id IN FLids)
    MATCH (d)-[:FORMALIZES]->(c:Subclaim)
    MERGE (f)-[:WEAKLY_FORMALIZES]->(c)
    WITH DISTINCT p, f
    MATCH (p)<-[wr:WEAKLY_FORMALIZES]-(f)
    DELETE wr
}

// Report outcome
WITH NLid
MATCH (p {id: NLid})
OPTIONAL MATCH (p)<-[:IS_SUBCLAIM_OF]-(c:Subclaim)
RETURN NLid AS nlId, count(DISTINCT c) AS subclaimCount