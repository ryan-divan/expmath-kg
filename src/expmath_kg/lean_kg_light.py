import json
from pathlib import Path
from neo4j import GraphDatabase

NEO4J_MIN_INT = -(2**63)
NEO4J_MAX_INT = 2**63 - 1

# Neo4j's range index rejects property values above a few KB. A handful of
# auto-generated declarations (e.g. equational_theories' Generated/All4x4Tables
# refutations) embed entire data tables in their Lean name, well past that
# limit, so anything over this length gets truncated.
MAX_INDEXED_NAME_LEN = 2000

CONSTRAINTS = [
    """
    CREATE CONSTRAINT lean_declaration_id IF NOT EXISTS
    FOR (d:LeanDeclaration) REQUIRE d.id IS UNIQUE;
    """,
    """
    CREATE CONSTRAINT external_declaration_key IF NOT EXISTS
    FOR (d:ExternalDeclaration) REQUIRE d.key IS UNIQUE;
    """,
    """
    CREATE INDEX lean_declaration_module_name IF NOT EXISTS
    FOR (d:LeanDeclaration) ON (d.module, d.name);
    """,
    """
    CREATE INDEX external_declaration_module_name IF NOT EXISTS
    FOR (d:ExternalDeclaration) ON (d.module, d.name);
    """
]

# Declaration creation only needs the current batch's own declarations, so it
# can run one batch at a time.
NODE_CYPHER_FILES = [
    "01_lean_declaration.cypher",
]

# Dependency-resolution queries MATCH LeanDeclaration nodes across the whole
# file (not just the current batch), so all NODE_CYPHER_FILES batches must
# finish first.
DEPENDENCY_CYPHER_FILES = [
    "02_declaration_dependency.cypher",
    "03_external_declaration.cypher"
]

# Number of declarations sent as a single query parameter per transaction.
# Keeps peak memory (client-side JSON + Bolt serialization, server-side
# parameter buffering) bounded by batch size instead of by file size.
BATCH_SIZE = 500

# Cap on the total serialized size (bytes) of a single batch. A fixed
# BATCH_SIZE alone isn't enough: declarations vary wildly in size (some
# projects have individual declarations from a few KB up to tens/hundreds of
# MB), so a batch of BATCH_SIZE declarations can still add up to more memory
# than Neo4j's transaction memory pool allows. Batches split on whichever of
# BATCH_SIZE / MAX_BATCH_BYTES is hit first.
MAX_BATCH_BYTES = 50_000_000

# Cap on the total dependency_refs + proof_dependency_refs count in a single
# batch. 02_declaration_dependency.cypher / 03_external_declaration.cypher
# UNWIND these refs into one row per ref, and Neo4j's planner inserts an Eager
# operator (read/write conflict on DEPENDS_ON, and on the module/name
# properties) that fully buffers those rows -- including the full matched
# LeanDeclaration nodes -- before any write executes. That row count, not
# declaration byte size, is what actually bounds memory here, so it needs its
# own cap alongside MAX_BATCH_BYTES.
MAX_BATCH_REFS = 20_000

# IN TRANSACTIONS OF $txRows ROWS chunk size for the dependency-resolution
# queries. The Eager buffering above applies per chunk (02) or per whole
# batch (03), so a smaller chunk reduces peak memory at the cost of more
# transaction overhead. Only batches that look risky (see
# _tx_rows_for_batch) drop below DEFAULT_TX_ROWS, so ordinary runs are
# unaffected.
DEFAULT_TX_ROWS = 1000
SAFE_TX_ROWS = 50
TX_ROWS_BYTES_THRESHOLD = 5_000_000
TX_ROWS_REFS_THRESHOLD = 2_000

POSTPROCESS_CYPHER_FILES = [
    "01_resolve_external.cypher",
    "02_clean_external.cypher"
]

DELETION_ATTRIBUTES = [
    "attributes",
    "level_params",
    "reducibility",
    "safety"
]

MODULE_DIR = Path(__file__).resolve().parent
CYPHER_DIR = MODULE_DIR / "cypher"

def _make_neo4j_safe(obj):
    """
    Recursively rewrite values that Neo4j/Bolt cannot serialize, in place.
    Mutates dicts/lists rather than rebuilding them, so peak memory is the
    parsed JSON tree once, not twice.
    """
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, int) and not isinstance(v, bool):
                if v < NEO4J_MIN_INT or v > NEO4J_MAX_INT:
                    obj[k] = str(v)
            elif isinstance(v, (dict, list)):
                _make_neo4j_safe(v)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, int) and not isinstance(v, bool):
                if v < NEO4J_MIN_INT or v > NEO4J_MAX_INT:
                    obj[i] = str(v)
            elif isinstance(v, (dict, list)):
                _make_neo4j_safe(v)

def _batches(items, batch_size):
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]

def _size_batches(items, sizes, refs, max_count, max_bytes, max_refs):
    """
    Yield (batch, batch_bytes, batch_refs) tuples, splitting `items` whenever
    max_count, max_bytes (summed over `sizes`), or max_refs (summed over
    `refs`) -- all aligned by index with `items` -- would be exceeded. A
    single item larger than max_bytes or max_refs on its own still gets its
    own batch rather than being dropped or blocking progress. Totals are
    yielded alongside each batch since recovering them afterwards (e.g. via
    list.index) would be O(n) per batch and wrong for duplicate items.
    """
    batch = []
    batch_bytes = 0
    batch_refs = 0
    for item, size, ref_count in zip(items, sizes, refs):
        if batch and (
            len(batch) >= max_count
            or batch_bytes + size > max_bytes
            or batch_refs + ref_count > max_refs
        ):
            yield batch, batch_bytes, batch_refs
            batch = []
            batch_bytes = 0
            batch_refs = 0
        batch.append(item)
        batch_bytes += size
        batch_refs += ref_count
    if batch:
        yield batch, batch_bytes, batch_refs

def _tx_rows_for_batch(batch_bytes, batch_refs):
    """
    Chunk size for IN TRANSACTIONS OF $txRows ROWS in the dependency-
    resolution queries. Batches that are large in bytes or ref count are the
    ones likely to have Neo4j's Eager operator buffer unusually large matched
    nodes per chunk (see MAX_BATCH_REFS), so only those get a smaller chunk
    size; everything else keeps the faster DEFAULT_TX_ROWS.
    """
    if batch_bytes > TX_ROWS_BYTES_THRESHOLD or batch_refs > TX_ROWS_REFS_THRESHOLD:
        return SAFE_TX_ROWS
    return DEFAULT_TX_ROWS

def export(URI, AUTH, DATABASE, kg_json_path, batch_size=BATCH_SIZE, max_batch_bytes=MAX_BATCH_BYTES,
           max_batch_refs=MAX_BATCH_REFS):
    node_queries = []
    for cypher_file in NODE_CYPHER_FILES:
        with open(CYPHER_DIR / "lean" / "import" / "light" / cypher_file, "r", encoding="utf-8") as f:
            node_queries.append(f.read())

    dependency_queries = []
    for cypher_file in DEPENDENCY_CYPHER_FILES:
        with open(CYPHER_DIR / "lean" / "import" / "light" / cypher_file, "r", encoding="utf-8") as f:
            dependency_queries.append(f.read())

    with open(kg_json_path, "r", encoding="utf-8") as f:
        parsed_data = json.load(f)
    _make_neo4j_safe(parsed_data)

    commands = parsed_data.get("commands", [])
    metadata = parsed_data.get("metadata", {})

    declarations = []
    for command in commands:
        declarations.extend(command.get("declarations", []))
    for declaration in declarations:
        for attr in DELETION_ATTRIBUTES:
            if attr in declaration:
                del declaration[attr]

        name = declaration.get("name")
        if isinstance(name, str) and len(name) > MAX_INDEXED_NAME_LEN:
            declaration["name"] = name[:MAX_INDEXED_NAME_LEN]

        for ref_attr in ("dependency_refs", "proof_dependency_refs"):
            for ref in declaration.get(ref_attr) or []:
                ref_name = ref.get("name") if isinstance(ref, dict) else None
                if isinstance(ref_name, str) and len(ref_name) > MAX_INDEXED_NAME_LEN:
                    ref["name"] = ref_name[:MAX_INDEXED_NAME_LEN]

    moduleName = metadata.get("module_name", "__unknown_module__")
    declaration_sizes = [len(json.dumps(d)) for d in declarations]
    declaration_refs = [
        len(d.get("dependency_refs") or []) + len(d.get("proof_dependency_refs") or [])
        for d in declarations
    ]

    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        with driver.session(database=DATABASE) as session:
            for constraint in CONSTRAINTS:
                session.run(constraint).consume()

            # Create declaration nodes one batch at a time, splitting on
            # whichever of batch_size / max_batch_bytes is hit first. Node
            # creation doesn't unwind refs, so ref count isn't a memory
            # driver here -- no ref cap needed.
            node_batches = _size_batches(
                declarations, declaration_sizes, declaration_refs, batch_size, max_batch_bytes, float("inf")
            )
            for batch, _batch_bytes, _batch_refs in node_batches:
                for query in node_queries:
                    result = session.run(query, declarations=batch, moduleName=moduleName)
                    print(result.single())

            # Only once every declaration node for this file exists can
            # cross-batch dependency references resolve correctly.
            dependency_batches = _size_batches(
                declarations, declaration_sizes, declaration_refs, batch_size, max_batch_bytes, max_batch_refs
            )
            for batch, batch_bytes, batch_refs in dependency_batches:
                tx_rows = _tx_rows_for_batch(batch_bytes, batch_refs)
                for cypher_file, query in zip(DEPENDENCY_CYPHER_FILES, dependency_queries):
                    print(
                        f"[dependency] file={cypher_file} batch_decls={len(batch)} "
                        f"batch_bytes={batch_bytes} batch_refs={batch_refs} tx_rows={tx_rows}"
                    )
                    result = session.run(query, declarations=batch, moduleName=moduleName, txRows=tx_rows)
                    print(result.single())

            print("Data inserted into Neo4j successfully.")

def postprocess(URI, AUTH, DATABASE):
    postprocess_queries = []

    for cypher_file in POSTPROCESS_CYPHER_FILES:
        with open(CYPHER_DIR / "lean" / "postprocess" / "light" / cypher_file, "r", encoding="utf-8") as f:
            postprocess_queries.append(f.read())

    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        with driver.session(database=DATABASE) as session:
            for query in postprocess_queries:
                result = session.run(query)
                print(result.single())
            print("Postprocessing completed successfully.")
