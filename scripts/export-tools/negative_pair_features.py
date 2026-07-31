"""
Compares Family A textual-containment metrics (get_features.py's rules
informalizer + tokenize()/containment_features()) between true :FORMALIZES
pairs and a large random sample of non-edges ("negative"/false pairs), across
every database in NEO4J_DATABASES.

For each configured database:
  1. Fetch every NaturalLanguageEntity (id, content) and FormalLanguageEntity
     (id, type_syntax, kind).
  2. Fetch the true (fl_id, nl_id) pairs connected by :FORMALIZES.
  3. Informalize every FL node once (rules renderer) and tokenize every NL/FL
     node once -- reused across both true and sampled-false pairs.
  4. Sample --sample-size random (nl_id, fl_id) combinations that are NOT a
     true edge (rejection sampling against the true-edge set).
  5. Compute the same containment_features() columns (c_NL_to_FL, c_FL_to_NL,
     sum_text, diff_text, absdiff_text, jaccard_text) for both groups.

Writes one combined CSV with a `pair_type` column (true/false) and
`source_database`, for downstream distribution comparison/plotting.

Read-only against Neo4j (no writes).

Usage: python negative_pair_features.py [-o negative_pair_features.csv]
                                         [--sample-size N]
"""

import argparse
import os
import random
import sys
from pathlib import Path

import dotenv
from neo4j import GraphDatabase

sys.path.insert(0, str(Path(__file__).resolve().parent))
import get_features  # noqa: E402

DEFAULT_SAMPLE_SIZE = 10000


def get_configured_databases():
    env_path = dotenv.find_dotenv()
    raw = dotenv.get_key(env_path, "NEO4J_DATABASES") or ""
    names = [d.strip() for d in raw.split(",") if d.strip()]
    if not names:
        raise SystemExit("NEO4J_DATABASES is not set in .env (comma-separated list of database names)")
    return names


def fetch_database(session):
    nl_rows = session.run(
        "MATCH (n:NaturalLanguageEntity) RETURN elementId(n) AS id, n.content AS content"
    ).data()
    fl_rows = session.run(
        "MATCH (n:FormalLanguageEntity) RETURN elementId(n) AS id, n.type_syntax AS type_syntax, n.kind AS kind"
    ).data()
    edge_rows = session.run(
        "MATCH (fl:FormalLanguageEntity)-[:FORMALIZES]->(nl:NaturalLanguageEntity) "
        "RETURN DISTINCT elementId(fl) AS fl_id, elementId(nl) AS nl_id"
    ).data()
    return nl_rows, fl_rows, edge_rows


def sample_false_pairs(nl_ids, fl_ids, true_set, target_n, rng):
    if not nl_ids or not fl_ids:
        return []
    max_possible = len(nl_ids) * len(fl_ids) - len(true_set)
    target_n = max(0, min(target_n, max_possible))

    sampled = set()
    attempts = 0
    max_attempts = target_n * 20 + 1000
    while len(sampled) < target_n and attempts < max_attempts:
        nl_id = rng.choice(nl_ids)
        fl_id = rng.choice(fl_ids)
        attempts += 1
        pair = (nl_id, fl_id)
        if pair in true_set or pair in sampled:
            continue
        sampled.add(pair)
    return list(sampled)


def process_database(session, db_name, sample_size, rng):
    print(f"[{db_name}] fetching nodes/edges...", file=sys.stderr)
    nl_rows, fl_rows, edge_rows = fetch_database(session)

    nl_by_id = {r["id"]: r for r in nl_rows}
    fl_by_id = {r["id"]: r for r in fl_rows}
    nl_ids = list(nl_by_id.keys())
    fl_ids = list(fl_by_id.keys())
    true_edges = [(r["nl_id"], r["fl_id"]) for r in edge_rows
                  if r["nl_id"] in nl_by_id and r["fl_id"] in fl_by_id]
    true_set = set(true_edges)

    print(f"[{db_name}] {len(nl_ids)} NL nodes, {len(fl_ids)} FL nodes, "
          f"{len(true_edges)} true edges", file=sys.stderr)

    print(f"[{db_name}] informalizing FL nodes (rules renderer)...", file=sys.stderr)
    fl_tokens = {}
    informalize_errors = 0
    for fl_id, fl in fl_by_id.items():
        text, error = get_features.render_rules({"type_syntax": fl["type_syntax"], "kind": fl["kind"]})
        if error:
            informalize_errors += 1
        fl_tokens[fl_id] = get_features.tokenize(text, "informalized")

    print(f"[{db_name}] tokenizing NL nodes...", file=sys.stderr)
    nl_tokens = {nl_id: get_features.tokenize(nl["content"] or "", "latex") for nl_id, nl in nl_by_id.items()}

    print(f"[{db_name}] sampling false pairs (target {sample_size})...", file=sys.stderr)
    false_pairs = sample_false_pairs(nl_ids, fl_ids, true_set, sample_size, rng)
    print(f"[{db_name}] sampled {len(false_pairs)} false pairs", file=sys.stderr)

    rows = []
    for pair_type, pairs in (("true", true_edges), ("false", false_pairs)):
        for nl_id, fl_id in pairs:
            features, is_empty = get_features.containment_features(nl_tokens[nl_id], fl_tokens[fl_id])
            rows.append({
                "source_database": db_name,
                "pair_type": pair_type,
                "nl_id": nl_id,
                "fl_id": fl_id,
                "empty_tokens": is_empty,
                **features,
            })

    return rows, informalize_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", default="negative_pair_features.csv",
                         help="Path to write the combined CSV (default: negative_pair_features.csv)")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE,
                         help=f"Target number of false pairs to sample per database (default: {DEFAULT_SAMPLE_SIZE})")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for false-pair sampling (default: 0)")
    args = parser.parse_args()

    dotenv.load_dotenv()
    databases = get_configured_databases()
    uri = os.environ["NEO4J_URI"]
    user = os.environ["NEO4J_USER"]
    password = os.environ["NEO4J_PASSWORD"]
    rng = random.Random(args.seed)

    all_rows = []
    total_informalize_errors = 0
    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        for db_name in databases:
            with driver.session(database=db_name) as session:
                rows, informalize_errors = process_database(session, db_name, args.sample_size, rng)
                all_rows.extend(rows)
                total_informalize_errors += informalize_errors
    finally:
        driver.close()

    columns = ["source_database", "pair_type", "nl_id", "fl_id", "empty_tokens",
               "c_NL_to_FL", "c_FL_to_NL", "sum_text", "diff_text", "absdiff_text", "jaccard_text"]
    out_path = Path(args.output)
    get_features.write_feature_table(all_rows, out_path, columns)

    n_true = sum(1 for r in all_rows if r["pair_type"] == "true")
    n_false = sum(1 for r in all_rows if r["pair_type"] == "false")
    print(f"Wrote {len(all_rows)} rows ({n_true} true, {n_false} false) to {out_path}", file=sys.stderr)
    print(f"Total FL informalize errors: {total_informalize_errors}", file=sys.stderr)


if __name__ == "__main__":
    main()
