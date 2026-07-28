"""
Turn the subgraph objects produced by export_subgraphs.py into flat
NLE/FLE pairs connected by a :FORMALIZES edge.

Each input object holds one NaturalLanguageEntity (NLE) plus a group of
FormalLanguageEntity (FLE) nodes that formalize it, along with the
FORMALIZES edges between them. This script walks those edges *within*
each object (never across objects) and emits one record per edge,
preserving the full node data (id, labels, properties) for both the
NLE and the FLE side.

Each record also carries structural degree counts computed from the
same subgraph object:

- fl_dependency_indegree / fl_dependency_outdegree: in/out-degree of the
  FLE side over depends_on_edges, restricted to this subgraph's own FLE
  group (DEPENDS_ON never crosses subgraphs).
- fl_group_size: total number of FLE nodes in this subgraph's group
  (the FORMALIZES multiplicity for this NLE).
- nl_contains_indegree / nl_contains_outdegree: in/out-degree of the NLE
  node over contains_edges (CONTAINS only ever touches the NLE and its
  blueprint ancestors/descendants in this export, never the FLE side).
- nl_contains_node_count: total number of nodes in the CONTAINS subgraph
  rooted at the NLE.

These are stored unnormalized so a later phase can normalize
dependency degrees against fl_group_size and contains degrees against
nl_contains_node_count.

Usage: python get_pairs.py <subgraphs.json> [-o pairs.json]
"""

import argparse
import json
import sys


def _index_nodes(*node_lists):
    index = {}
    for nodes in node_lists:
        for node in nodes:
            index[node["id"]] = node
    return index


def _degree_counts(rels, node_ids):
    indegree = {node_id: 0 for node_id in node_ids}
    outdegree = {node_id: 0 for node_id in node_ids}
    for rel in rels:
        if rel["startId"] in outdegree:
            outdegree[rel["startId"]] += 1
        if rel["endId"] in indegree:
            indegree[rel["endId"]] += 1
    return indegree, outdegree


def extract_pairs(subgraphs):
    pairs = []
    for subgraph in subgraphs:
        nle = subgraph["natural_language_entity"]
        fles = subgraph["formal_language_entities"]
        nodes_by_id = _index_nodes([nle], fles)

        depends_on_edges = subgraph.get("depends_on_edges", [])
        fl_ids = [fl["id"] for fl in fles]
        fl_indegree, fl_outdegree = _degree_counts(depends_on_edges, fl_ids)
        fl_group_size = len(fles)

        contains_edges = subgraph.get("contains_edges", [])
        contains_nodes = subgraph.get("contains_nodes", [])
        nl_indegree, nl_outdegree = _degree_counts(contains_edges, [nle["id"]])
        nl_contains_node_count = len(contains_nodes)

        for edge in subgraph["formalizes_edges"]:
            start = nodes_by_id.get(edge["startId"])
            end = nodes_by_id.get(edge["endId"])
            if start is None or end is None:
                continue

            if start["id"] == nle["id"]:
                nl_node, fl_node = start, end
            else:
                nl_node, fl_node = end, start

            pairs.append({
                "natural_language_entity": nl_node,
                "formal_language_entity": fl_node,
                "formalizes_edge": {
                    "id": edge["id"],
                    "properties": edge["properties"],
                },
                "fl_dependency_indegree": fl_indegree[fl_node["id"]],
                "fl_dependency_outdegree": fl_outdegree[fl_node["id"]],
                "fl_group_size": fl_group_size,
                "nl_contains_indegree": nl_indegree[nle["id"]],
                "nl_contains_outdegree": nl_outdegree[nle["id"]],
                "nl_contains_node_count": nl_contains_node_count,
            })
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Path to subgraphs.json (list of subgraph objects)")
    parser.add_argument("-o", "--output", help="Path to write pairs JSON (default: stdout)")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        subgraphs = json.load(f)

    pairs = extract_pairs(subgraphs)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(pairs, f, indent=2)
        print(f"Wrote {len(pairs)} pairs to {args.output}", file=sys.stderr)
    else:
        json.dump(pairs, sys.stdout, indent=2)


if __name__ == "__main__":
    main()
