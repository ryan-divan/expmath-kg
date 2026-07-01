"""
Build the cleaned math KG from latex-kg JSON plus the matching TeX source.

Usage:
    python pytools/extractor.py kg.json output.json

The input JSON is already a KG-shaped parse with entities and relations. This
script keeps only the nodes we want in Neo4j, recovers clean environment text
from the TeX source, and lifts refs/cites/labels from parse-level nodes onto the
nearest kept node. Every output node gets provenance from the Rust KG.
"""

import argparse
import json
import sys
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentence_parser.regex_splitter import clean_latex, split_sentences


STRUCTURE_KINDS = {"document", "section"}

ENVIRONMENT_KINDS = {"environment", "math_environment"}

SENTENCE_KIND = "sentence"
SENTENCE_RELATION_KIND = "has_sentence"


def load_json(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_tex(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return f.readlines()

# extract tex from start and end positions, inclusive of start and exclusive of end
def tex_slice(lines: list[str], start: list[int] | None, end: list[int] | None) -> str:
    if start is None or end is None:
        return ""

    start_line, start_col = start
    end_line, end_col = end

    if start_line == end_line:
        return lines[start_line][start_col:end_col]

    parts = [lines[start_line][start_col:]]
    parts.extend(lines[start_line + 1 : end_line])
    parts.append(lines[end_line][:end_col])
    return "".join(parts)

# get the source span for an entity
def source_span(entity: dict[str, Any]) -> dict[str, int | None]:
    if isinstance(entity.get("source_span"), dict):
        return entity["source_span"]

    start = entity.get("start")
    end = entity.get("end")
    return {
        "start_line": start[0] if start else None,
        "start_col": start[1] if start else None,
        "end_line": end[0] if end else None,
        "end_col": end[1] if end else None,
    }

# keep an entity if it is a structural or environment node, as defined by STRUCTURE_KINDS and ENVIRONMENT_KINDS
def keep(entity: dict[str, Any]) -> bool:
    return entity.get("kind") in STRUCTURE_KINDS | ENVIRONMENT_KINDS


def start_key(entity: dict[str, Any]) -> tuple[int, int, str]:
    start = entity.get("start") or [0, 0]
    return start[0], start[1], entity["id"]


def citation_entity(key: str) -> dict[str, Any]:
    return {
        "id": f"cite:{key}",
        "kind": "citation",
        "subkind": "bibliography_key",
        "name": key,
        "title": key,
        "labels": [],
        "parent_id": None,
        "depth": None,
        "source_span": None,
        "provenance": None,
        "citation_key": key,
    }


def document_entity(provenance: dict[str, Any]) -> dict[str, Any]:
    filename = provenance["filename"]
    suffix = Path(filename).suffix
    return {
        "id": f"{provenance['ns']}:document",
        "kind": "document",
        "subkind": suffix[1:] if suffix else None,
        "name": filename,
        "title": filename,
        "labels": [],
        "parent_id": None,
        "depth": 0,
        "source_span": None,
        "provenance": deepcopy(provenance),
    }


def sentence_entity(
    parent_node: dict[str, Any],
    sentence: str,
    sentence_index: int,
) -> dict[str, Any]:
    sentence_number = sentence_index + 1
    return {
        "id": f"{parent_node['id']}:S{sentence_number:05d}",
        "kind": SENTENCE_KIND,
        "subkind": SENTENCE_KIND,
        "name": f"sentence {sentence_number}",
        "title": None,
        "labels": [],
        "parent_id": parent_node["id"],
        "depth": parent_node["depth"] + 1 if parent_node.get("depth") is not None else None,
        "source_span": deepcopy(parent_node.get("source_span")),
        "provenance": deepcopy(parent_node.get("provenance")),
        "content": sentence,
        "embedding": None,
        "sentence_index": sentence_index,
    }


def root_provenance(data: dict[str, Any]) -> dict[str, Any] | None:
    if data.get("provenance"):
        return data["provenance"]

    for entity in data["entities"]:
        if entity.get("provenance"):
            return entity["provenance"]
    return None


def provenance_for(entity_id: str, provenance: dict[str, Any] | None) -> dict[str, Any] | None:
    if provenance is None:
        return None

    inputs = provenance.get("inputs", [])
    if inputs:
        namespace = entity_id.split(":", 1)[0]
        for item in inputs:
            if item.get("ns") == namespace:
                return deepcopy(item)

    return deepcopy(provenance)


def merged_inputs(provenance: dict[str, Any] | None) -> list[dict[str, Any]]:
    return provenance.get("inputs", []) if provenance else []


def merged_document_ids(provenance: dict[str, Any] | None) -> set[str]:
    if not merged_inputs(provenance):
        return set()
    return {f"{provenance['hash'][:12]}:E00001"}


def document_id_for(entity_id: str) -> str:
    namespace = entity_id.split(":", 1)[0]
    return f"{namespace}:document"


def source_files(provenance: dict[str, Any] | None) -> dict[str, list[str]]:
    if provenance is None:
        return {}
    inputs = provenance.get("inputs")
    if inputs:
        return {item["ns"]: load_tex(item["input"]) for item in inputs}
    source = load_tex(provenance["input"])
    return {"": source, provenance["hash"][:12]: source}


def source_for(entity_id: str, sources: dict[str, list[str]]) -> list[str]:
    namespace = entity_id.split(":", 1)[0] if ":" in entity_id else ""
    return sources[namespace]


def document_title(provenance: dict[str, Any] | None) -> str:
    return provenance.get("filename", "document") if provenance else "document"


def document_subkind(provenance: dict[str, Any] | None) -> str | None:
    filename = document_title(provenance)
    suffix = Path(filename).suffix
    return suffix[1:] if suffix else None


def extract(input_json: str) -> dict[str, list[dict[str, Any]]]:
    data = load_json(input_json)

    raw_entities = data["entities"]
    raw_relations = data["relations"]
    by_id = {entity["id"]: entity for entity in raw_entities}
    provenance = root_provenance(data)
    sources = source_files(provenance)
    skip_ids = merged_document_ids(provenance)
    namespace_order = {
        item["ns"]: index
        for index, item in enumerate(provenance.get("inputs", []) if provenance else [])
    }

    def order_key(entity: dict[str, Any]) -> tuple[int, int, int, str]:
        namespace = entity["id"].split(":", 1)[0] if ":" in entity["id"] else ""
        line, col, entity_id = start_key(entity)
        return namespace_order.get(namespace, 0), line, col, entity_id

    parent = {
        relation["to"]: relation["from"]
        for relation in raw_relations
        if relation["kind"] == "contains"
    }

    kept_ids = {
        entity["id"]
        for entity in raw_entities
        if keep(entity) and entity["id"] not in skip_ids
    }

    def kept_ancestor(entity_id: str | None) -> str | None:
        while entity_id is not None and entity_id not in kept_ids:
            entity_id = parent.get(entity_id)
        return entity_id

    kept_parent = {entity_id: kept_ancestor(parent.get(entity_id)) for entity_id in kept_ids}
    if merged_inputs(provenance):
        for entity_id, parent_id in list(kept_parent.items()):
            if parent_id is None:
                kept_parent[entity_id] = document_id_for(entity_id)

    depth_cache: dict[str, int] = {}

    def depth(entity_id: str) -> int:
        if entity_id not in kept_parent:
            return 0
        if entity_id not in depth_cache:
            parent_id = kept_parent[entity_id]
            depth_cache[entity_id] = 0 if parent_id is None else depth(parent_id) + 1
        return depth_cache[entity_id]

    entities: list[dict[str, Any]] = []
    entity_by_id: dict[str, dict[str, Any]] = {}
    sentence_relations: list[tuple[str, str]] = []

    for item in merged_inputs(provenance):
        node = document_entity(item)
        entities.append(node)
        entity_by_id[node["id"]] = node

    for raw in sorted((by_id[entity_id] for entity_id in kept_ids), key=order_key):
        kind = raw.get("kind", "entity")
        node_provenance = provenance_for(raw["id"], provenance)
        title = raw.get("title")
        subkind = raw.get("subkind")
        if kind == "document":
            title = document_title(node_provenance)
            subkind = document_subkind(node_provenance)
        node = {
            "id": raw["id"],
            "kind": kind,
            "subkind": subkind,
            "name": title or subkind or kind,
            "title": title,
            "labels": list(raw.get("labels", [])),
            "parent_id": kept_parent[raw["id"]],
            "depth": depth(raw["id"]),
            "source_span": source_span(raw),
            "provenance": node_provenance,
        }

        if kind in ENVIRONMENT_KINDS:
            content = tex_slice(source_for(raw["id"], sources), raw.get("start"), raw.get("end"))
            node["content"] = clean_latex(content).strip()

        entities.append(node)
        entity_by_id[node["id"]] = node

        if kind in ENVIRONMENT_KINDS:
            for sentence_index, sentence in enumerate(
                sentence.strip()
                for sentence in split_sentences(node["content"], clean=False)
                if sentence.strip()
            ):
                sentence_node = sentence_entity(node, sentence, sentence_index)
                entities.append(sentence_node)
                entity_by_id[sentence_node["id"]] = sentence_node
                sentence_relations.append((node["id"], sentence_node["id"]))

    for raw in raw_entities:
        if raw.get("kind") == "label_def":
            owner_id = kept_ancestor(raw.get("parent"))
            if owner_id is not None:
                entity_by_id[owner_id]["labels"].append(raw["content"])

    relations: list[dict[str, Any]] = []
    seen_relations: set[tuple[tuple[str, Any], ...]] = set()

    def add_relation(kind: str, source: str, target: str, **extra: Any) -> None:
        relation = {"kind": kind, "from": source, "to": target}
        relation.update({key: value for key, value in extra.items() if value is not None})
        key = tuple(sorted(relation.items()))
        if key not in seen_relations:
            seen_relations.add(key)
            relations.append(relation)

    for entity_id, parent_id in kept_parent.items():
        if parent_id is not None:
            add_relation("contains", parent_id, entity_id)

    for parent_id, sentence_id in sentence_relations:
        add_relation(SENTENCE_RELATION_KIND, parent_id, sentence_id)

    siblings = defaultdict(list)
    for entity_id, parent_id in kept_parent.items():
        if parent_id is not None:
            siblings[parent_id].append(entity_id)

    for child_ids in siblings.values():
        previous_id = None
        for entity_id in sorted(child_ids, key=lambda eid: order_key(by_id[eid])):
            if previous_id is not None:
                add_relation("follows", entity_id, previous_id)
            previous_id = entity_id

    for relation in raw_relations:
        if relation["kind"] != "refers_to":
            continue
        ref = by_id[relation["from"]]
        label = by_id[relation["to"]]
        source_id = kept_ancestor(ref.get("parent"))
        target_id = kept_ancestor(label.get("parent"))
        if source_id is not None and target_id is not None:
            add_relation("refers_to", source_id, target_id, label=ref.get("content"))

    citation_keys = set()
    for raw in raw_entities:
        if raw.get("kind") != "citation":
            continue
        source_id = kept_ancestor(raw.get("parent"))
        citation_key = raw.get("content") or raw.get("citation_key") or raw["id"].removeprefix("cite:")
        citation_keys.add(citation_key)
        if source_id is not None:
            add_relation("cites", source_id, f"cite:{citation_key}", citation_key=citation_key)

    for relation in raw_relations:
        if relation["kind"] == "cites" and str(relation["to"]).startswith("cite:"):
            source_id = kept_ancestor(relation["from"])
            citation_key = relation["to"].removeprefix("cite:")
            citation_keys.add(citation_key)
            if source_id is not None:
                add_relation("cites", source_id, relation["to"], citation_key=citation_key)

    for key in sorted(citation_keys):
        node = citation_entity(key)
        node["provenance"] = provenance_for("", provenance)
        entities.append(node)

    return {"entities": entities, "relations": relations}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_json")
    parser.add_argument("output_json")
    args = parser.parse_args()

    output = extract(args.input_json)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"Wrote {len(output['entities'])} entities to {args.output_json}")
    print(f"Wrote {len(output['relations'])} relations to {args.output_json}")


if __name__ == "__main__":
    main()
