"""
Embed sentence nodes in a KG JSON file.

Usage:
    python -m pytools.embedder input_kg.json output_kg.json
    python -m pytools.embedder input_kg.json --in-place

Only nodes with kind == "sentence" are embedded. The embedding is written to
the node's "embedding" field as a JSON list of floats.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_MODEL_NAME = "uw-math-ai/MathLeap-Qwen-8B"
SENTENCE_KIND = "sentence"


def hf_token() -> str | None:
    try:
        import dotenv
    except ImportError:
        return os.environ.get("HF_TOKEN")

    dotenv.load_dotenv()
    return dotenv.get_key(".env", "HF_TOKEN") or os.environ.get("HF_TOKEN")


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    entities = data.get("entities")
    if not isinstance(entities, list):
        raise ValueError(f"{path} must contain an 'entities' list")
    return data


def write_json(path: str | Path, data: Any) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def load_sentence_transformer(model_name: str, device: str | None = None) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is required to embed KG sentence nodes. "
            "Install dependencies from requirements.txt."
        ) from exc

    kwargs: dict[str, Any] = {"trust_remote_code": True}
    if device is not None:
        kwargs["device"] = device
    return SentenceTransformer(model_name, token=hf_token(), **kwargs)


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in ("sentence-transformers", "torch", "numpy"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def sentence_nodes(data: dict[str, Any], *, force: bool = False) -> list[dict[str, Any]]:
    nodes = []
    for node in data["entities"]:
        if not isinstance(node, dict) or node.get("kind") != SENTENCE_KIND:
            continue
        content = node.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        if not force and node.get("embedding") is not None:
            continue
        nodes.append(node)
    return nodes


def encode_texts(
    model: Any,
    texts: list[str],
    *,
    batch_size: int,
    normalize_embeddings: bool,
    device: str | None = None,
) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "normalize_embeddings": normalize_embeddings,
    }
    if device is not None:
        kwargs["device"] = device

    try:
        encoded = model.encode(texts, **kwargs)
    except TypeError:
        encoded = model.encode(texts)

    vectors = np.asarray(encoded, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    if vectors.ndim != 2:
        raise ValueError(f"Embedding model returned an array with shape {vectors.shape}")
    return vectors


def embed_kg(
    input_json: str | Path,
    output_json: str | Path,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 32,
    device: str | None = None,
    normalize_embeddings: bool = True,
    force: bool = False,
    encoder: Any | None = None,
) -> dict[str, Any]:
    data = load_json(input_json)
    nodes = sentence_nodes(data, force=force)

    if nodes:
        model = encoder if encoder is not None else load_sentence_transformer(model_name, device=device)
        embeddings = encode_texts(
            model,
            [str(node["content"]) for node in nodes],
            batch_size=batch_size,
            normalize_embeddings=normalize_embeddings,
            device=device,
        )

        embedding_dim = int(embeddings.shape[1]) if embeddings.ndim == 2 and embeddings.shape[0] else 0
        for node, embedding in zip(nodes, embeddings, strict=True):
            node["embedding"] = embedding.astype(float).tolist()
            node["embedding_model"] = model_name
            node["embedding_dim"] = embedding_dim
    else:
        embedding_dim = 0

    metadata_payload = {
        "model_name": model_name,
        "embedding_dim": embedding_dim,
        "normalized": normalize_embeddings,
        "sentence_node_count": len(nodes),
        "package_versions": package_versions(),
    }
    data.setdefault("metadata", {})
    if isinstance(data["metadata"], dict):
        data["metadata"]["sentence_embedding"] = metadata_payload

    write_json(output_json, data)
    return metadata_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_json")
    parser.add_argument("output_json", nargs="?")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device")
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--force", action="store_true", help="Recompute existing sentence embeddings.")
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite input_json. If omitted, output_json is required.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.in_place:
        output_json = args.input_json
    elif args.output_json:
        output_json = args.output_json
    else:
        parser.error("output_json is required unless --in-place is set")

    metadata_payload = embed_kg(
        args.input_json,
        output_json,
        model_name=args.model,
        batch_size=args.batch_size,
        device=args.device,
        normalize_embeddings=not args.no_normalize,
        force=args.force,
    )
    print(
        f"Embedded {metadata_payload['sentence_node_count']} sentence node(s) "
        f"with {metadata_payload['model_name']} into {output_json}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
