"""Export a Neo4j knowledge-graph database to a lean-finder JSONL corpus.

`download_corpus.py` fetches the published mathlib corpora; this is the same step
for a graph you built yourself. The output goes straight into `build_index.py`,
so the full path from a database to a queryable index is:

    python kg_corpus.py  --database carleson --out data/carleson.jsonl
    python build_index.py --inputs data/carleson.jsonl \
                          --outputs data/carleson.index --devices mps
    python search.py --version carleson "the Carleson operator is bounded"

The schema is the one `build_index.py:format_entry` and `server.py` already
expect, mapped from the expmath-kg `LeanDeclaration` node:

    path        <- module, dots to slashes      typeFull   <- type_full
    name        <- name                         docString  <- doc_string
    kind        <- kind                         informal_* <- "" (no pairs here)

`type_full` is what the lean-kg extractor emits as `typeFull`: `Meta.ppExpr` with
`pp.notation := false`, which is what the model was trained to index. Databases
imported before that change carry `type_pretty` or `type_syntax` instead; this
script refuses those rather than writing a corpus of empty types, because such an
index builds without error and then retrieves nothing.

Compiler-generated declarations are skipped by default. They render to the same
text as the theorem they were generated from, so indexing them inserts duplicate
vectors and makes the top hit a coin flip between a real theorem and its own
`.eq_1` lemma.
"""

import argparse
import json
import os
import sys
import time


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# The properties this reads. Named explicitly so a schema change surfaces as a
# missing field rather than a silently blank column.
TYPE_FIELD = "type_full"

CYPHER = """
MATCH (d:LeanDeclaration)
{where}
RETURN d.name AS name,
       d.kind AS kind,
       d.module AS module,
       d.{type_field} AS type_full,
       d.doc_string AS doc_string
ORDER BY d.module, d.name
"""


def connect():
    """Neo4j driver, with credentials from the environment or a .env.

    Same split as every other script that touches the graph: NEO4J_URI /
    NEO4J_USER / NEO4J_PASSWORD are machine-level secrets and live in .env,
    while the database is a required command-line argument because it selects
    which graph is read.
    """
    try:
        import dotenv
    except ImportError:
        sys.exit("this script needs python-dotenv (pip install python-dotenv)")
    dotenv.load_dotenv()

    missing = [n for n in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD")
               if not os.environ.get(n)]
    if missing:
        sys.exit("missing Neo4j credential(s) in the environment or .env: "
                 + ", ".join(missing))
    try:
        from neo4j import GraphDatabase
    except ImportError:
        sys.exit("this script needs the neo4j driver (pip install neo4j)")
    return GraphDatabase.driver(os.environ["NEO4J_URI"],
                                auth=(os.environ["NEO4J_USER"],
                                      os.environ["NEO4J_PASSWORD"]))


def export(driver, database, out_path, include_generated=False,
           allow_missing_type=False):
    """Write one database to `out_path`. Returns (written, missing_type)."""
    where = "" if include_generated else "WHERE coalesce(d.is_generated, false) = false"
    cypher = CYPHER.format(where=where, type_field=TYPE_FIELD)

    written = missing = 0
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with driver.session(database=database) as session, \
            open(out_path, "w", encoding="utf-8") as handle:
        for record in session.run(cypher):
            module = record["module"] or "__unknown_module__"
            type_full = record["type_full"] or ""
            if not type_full:
                missing += 1
            handle.write(json.dumps({
                "path": module.replace(".", "/"),
                "kind": record["kind"] or "",
                "name": record["name"] or "",
                "typeFull": type_full,
                "informal_name": "",
                "informal_description": "",
                "docString": record["doc_string"] or "",
            }, ensure_ascii=False) + "\n")
            written += 1

    if written and missing == written and not allow_missing_type:
        os.remove(out_path)
        sys.exit(
            f"every one of {written} declarations in '{database}' has an empty "
            f"'{TYPE_FIELD}'. That database was imported before the typeFull "
            f"extractor change, so an index built from it would retrieve "
            f"nothing. Re-import it, or pass --allow-missing-type.")
    return written, missing


def main():
    p = argparse.ArgumentParser(
        description="Export a Neo4j database to a lean-finder JSONL corpus.")
    p.add_argument("--database", required=True, help="Neo4j database name")
    p.add_argument("--out", required=True, help="output JSONL path")
    p.add_argument("--include-generated", action="store_true",
                   help="also index compiler-generated declarations (they share "
                        "text with their parent, so this adds duplicate vectors)")
    p.add_argument("--allow-missing-type", action="store_true",
                   help="write the corpus even if every typeFull is empty")
    args = p.parse_args()

    driver = connect()
    try:
        log(f"exporting '{args.database}' -> {args.out}")
        written, missing = export(driver, args.database, args.out,
                                  include_generated=args.include_generated,
                                  allow_missing_type=args.allow_missing_type)
    finally:
        driver.close()

    log(f"wrote {written} entries")
    if missing:
        log(f"WARNING: {missing} entries have an empty typeFull")
    log(f"next: python build_index.py --inputs {args.out} "
        f"--outputs {os.path.splitext(args.out)[0]}.index --devices mps")


if __name__ == "__main__":
    main()
