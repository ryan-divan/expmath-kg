"""
Merge multiple subgraphs.json files (as produced by export_subgraphs.py) into
a single combined JSON file, without modifying or deleting the inputs.

Each input may be:
  - a path to a subgraphs.json file, or
  - a directory containing a subgraphs.json file (matching export_subgraphs.py's
    convention of writing to an output directory named after the source database)

Subgraphs are keyed by their NaturalLanguageEntity's elementId. Since Neo4j
elementIds embed a database-specific identifier, subgraphs pulled from
different source databases will not collide; the same subgraphs.json merged
in twice (or an NLE exported twice, e.g. by rerunning export_subgraphs.py
against an unchanged database) will collide and is deduplicated, keeping the
first occurrence and reporting how many duplicates were dropped.

Usage: python merge_subgraphs.py <input ...> [-o merged_subgraphs.json]
"""

import argparse
import json
import sys
from pathlib import Path


def resolve_input_path(raw_path):
    path = Path(raw_path)
    if path.is_dir():
        path = path / "subgraphs.json"
    if not path.is_file():
        raise FileNotFoundError(f"No subgraphs.json found at {raw_path!r}")
    return path


def load_subgraphs(path):
    with open(path, encoding="utf-8") as f:
        subgraphs = json.load(f)
    if not isinstance(subgraphs, list):
        raise ValueError(f"{path}: expected a JSON list of subgraphs")
    return subgraphs


def merge_subgraphs(paths):
    merged = []
    seen_nle_ids = {}
    duplicate_count = 0

    for path in paths:
        subgraphs = load_subgraphs(path)
        added = 0
        for subgraph in subgraphs:
            nle_id = subgraph["natural_language_entity"]["id"]
            if nle_id in seen_nle_ids:
                duplicate_count += 1
                continue
            seen_nle_ids[nle_id] = path
            merged.append(subgraph)
            added += 1
        print(f"  {path}: {added} added, {len(subgraphs) - added} duplicate(s) skipped", file=sys.stderr)

    return merged, duplicate_count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="subgraphs.json files, or directories containing one")
    parser.add_argument("-o", "--output", default="merged_subgraphs.json", help="path to write the merged JSON (default: merged_subgraphs.json)")
    args = parser.parse_args()

    paths = [resolve_input_path(raw) for raw in args.inputs]

    print(f"Merging {len(paths)} input file(s):", file=sys.stderr)
    merged, duplicate_count = merge_subgraphs(paths)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, default=str)

    print(f"Wrote {len(merged)} merged subgraphs ({duplicate_count} duplicate(s) skipped) to {out_path}")


if __name__ == "__main__":
    main()
