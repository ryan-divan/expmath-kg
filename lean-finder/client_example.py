"""
Example client for the lean-finder retrieval server.

Start the server first:
    python server.py

Then run this script:
    python client_example.py

You can also use it as a library:
    from client_example import search, embed, embed_by_path, find_intermediary_lemmas
    results = search("Terminal Objects are Zero Objects", top_k=5)
    vec = embed("Terminal Objects are Zero Objects")
    entry_vec = embed_by_path(path="Mathlib.CategoryTheory.Limits.Shapes.ZeroObjects.terminal_iso_zero")
    entry_vec = embed_by_path(name="terminal_iso_zero")
    picks = find_intermediary_lemmas("Terminal Objects are Zero Objects", k=5)
"""

import argparse
import json
import urllib.error
import urllib.request
from typing import List, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEFAULT_HOST = "localhost"
DEFAULT_PORT = 8000
DEFAULT_VERSION = "v4.28.0"


# ---------------------------------------------------------------------------
# Client helpers
# ---------------------------------------------------------------------------

def _base_url(host: str, port: int) -> str:
    return f"http://{host}:{port}"


def health_check(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> dict:
    url = f"{_base_url(host, port)}/health"
    with urllib.request.urlopen(url) as resp:
        return json.loads(resp.read())


def list_versions(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> dict:
    url = f"{_base_url(host, port)}/versions"
    with urllib.request.urlopen(url) as resp:
        return json.loads(resp.read())


def search(
    query: str,
    top_k: int = 10,
    version: str = DEFAULT_VERSION,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> List[dict]:
    """
    Query the lean-finder server and return a list of result dicts.

    Each result has:
        score, formal_name, informal_name, kind, type,
        informal_description, path
    """
    payload = json.dumps({
        "inputs": query,
        "top_k": top_k,
        "version": version,
    }).encode()

    req = urllib.request.Request(
        f"{_base_url(host, port)}/search",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read())
            return data.get("results", [])
    except urllib.error.HTTPError as e:
        body = json.loads(e.read())
        raise RuntimeError(body.get("detail", str(e))) from e


def embed(
    text: str,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> List[float]:
    """
    Get the embedding for any phrase, using the same query-instruction
    wrapping as `search`.
    """
    payload = json.dumps({"text": text}).encode()

    req = urllib.request.Request(
        f"{_base_url(host, port)}/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read())
            return data["embedding"]
    except urllib.error.HTTPError as e:
        body = json.loads(e.read())
        raise RuntimeError(body.get("detail", str(e))) from e


def embed_by_path(
    path: Optional[str] = None,
    name: Optional[str] = None,
    version: str = DEFAULT_VERSION,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> dict:
    """
    Get the exact embedding stored in the index for a Lean statement,
    identified by its dotted path (e.g. "Mathlib.Algebra.Group.Defs.Group")
    and/or its fully-qualified name (e.g. "Group"). Provide at least one.

    Returns a dict with: embedding, path, formal_name
    """
    payload = json.dumps({"path": path, "name": name, "version": version}).encode()

    req = urllib.request.Request(
        f"{_base_url(host, port)}/embed_by_path",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = json.loads(e.read())
        raise RuntimeError(body.get("detail", str(e))) from e


def search_by_vector(
    embedding: List[float],
    top_k: int = 10,
    version: str = DEFAULT_VERSION,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> List[dict]:
    """
    Like `search`, but skips the text-embedding step — nearest neighbors
    of an arbitrary vector (e.g. a residual from `find_intermediary_lemmas`).
    """
    payload = json.dumps({
        "embedding": embedding,
        "top_k": top_k,
        "version": version,
    }).encode()

    req = urllib.request.Request(
        f"{_base_url(host, port)}/search_by_vector",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read())
            return data.get("results", [])
    except urllib.error.HTTPError as e:
        body = json.loads(e.read())
        raise RuntimeError(body.get("detail", str(e))) from e


# ---------------------------------------------------------------------------
# Intermediary-lemma search (orthogonal matching pursuit)
# ---------------------------------------------------------------------------

def find_intermediary_lemmas(
    theorem: str,
    k: int = 5,
    candidate_pool: int = 30,
    version: str = DEFAULT_VERSION,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> List[dict]:
    """
    Greedily find up to `k` corpus entries whose span best reconstructs the
    theorem's embedding — a rough proxy for "intermediary lemmas used in its
    proof". This is orthogonal matching pursuit (OMP) over the embedding
    space:

        residual = theorem_embedding
        repeat k times:
            pick <- nearest corpus entry to `residual` (excluding picks so far)
            re-fit theorem_embedding as a least-squares combination of all
                picks so far; residual <- theorem_embedding - that fit

    Each returned dict has the usual search-result fields plus
    'residual_ratio': ||residual|| / ||theorem_embedding|| *before* this pick
    was made (1.0 for the first pick; falls toward 0 as picks explain more
    of the theorem). Note: this assumes lemma meanings roughly compose
    additively in embedding space, which is a real assumption, not a
    guarantee — treat results as a starting point to inspect, not ground truth.
    """
    theorem_emb = np.array(embed(theorem, host=host, port=port), dtype=np.float64)
    target_norm = np.linalg.norm(theorem_emb)

    picks: List[dict] = []
    picked_vecs: List[np.ndarray] = []
    picked_paths = set()
    residual = theorem_emb.copy()

    for _ in range(k):
        candidates = search_by_vector(
            residual.tolist(), top_k=candidate_pool, version=version, host=host, port=port
        )
        next_hit = next((c for c in candidates if c["path"] not in picked_paths), None)
        if next_hit is None:
            break

        entry = embed_by_path(path=next_hit["path"], version=version, host=host, port=port)
        vec = np.array(entry["embedding"], dtype=np.float64)

        picked_paths.add(next_hit["path"])
        picked_vecs.append(vec)
        picks.append({**next_hit, "residual_ratio": float(np.linalg.norm(residual) / target_norm)})

        A = np.stack(picked_vecs)  # (n_picked, dim)
        coeffs, *_ = np.linalg.lstsq(A.T, theorem_emb, rcond=None)
        residual = theorem_emb - A.T @ coeffs

    return picks


def _print_lemma_chain(theorem: str, picks: List[dict]) -> None:
    print(f"\n{'='*60}")
    print(f"Theorem: {theorem!r}")
    print("="*60)
    if not picks:
        print("  (no picks)")
        return
    for i, p in enumerate(picks, 1):
        print(f"  [{i}] unexplained-before={p['residual_ratio']:.3f}  {p['formal_name']}")
        print(f"       path : {p['path']}")
        print(f"       type : {p['type']}")


# ---------------------------------------------------------------------------
# Pretty-print helper
# ---------------------------------------------------------------------------

def _print_results(query: str, results: List[dict]) -> None:
    print(f"\n{'='*60}")
    print(f"Query: {query!r}")
    print("="*60)
    if not results:
        print("  (no results)")
        return
    for i, r in enumerate(results, 1):
        print(f"  [{i}] score={r['score']:.4f}  {r['formal_name']}")
        print(f"       path : {r['path']}")
        print(f"       type : {r['type']}")
        if r.get("informal_description"):
            print(f"       desc : {r['informal_description'][:120]}")


# ---------------------------------------------------------------------------
# Demo queries
# ---------------------------------------------------------------------------

DEMO_QUERIES = [
    {
        "query": "For any two parallel morphisms $f, g : X \\to Y$ in a category $\\mathcal{C}$, the object assigned to `one` by the parallel pair functor $\\text{parallelPair}(f, g)$ is $Y$. That is, $\\text{parallelPair}(f, g)(\\text{one}) = Y$.",
        "top_k": 3,
        "version": "v4.19.0",
    },
    {
        "query": "Terminal Objects are Zero Objects",
        "top_k": 5,
        "version": "v4.28.0",
    },
]


def main(host: str, port: int) -> None:
    print(f"Connecting to lean-finder server at {host}:{port}")

    # Liveness check
    try:
        status = health_check(host, port)
        print(f"Health: {status}")
    except Exception as e:
        print(f"ERROR: Server not reachable — {e}")
        return

    # Available versions
    ver_info = list_versions(host, port)
    print(f"Available versions: {ver_info['versions']}  (default: {ver_info['default']})")

    # Run demo queries
    for item in DEMO_QUERIES:
        results = search(
            query=item["query"],
            top_k=item.get("top_k", 5),
            version=item.get("version", DEFAULT_VERSION),
            host=host,
            port=port,
        )
        _print_results(item["query"], results)

    # Demo: intermediary-lemma search via orthogonal matching pursuit
    demo_theorem = DEMO_QUERIES[-1]["query"]
    demo_version = DEMO_QUERIES[-1].get("version", DEFAULT_VERSION)
    picks = find_intermediary_lemmas(demo_theorem, k=5, version=demo_version, host=host, port=port)
    _print_lemma_chain(demo_theorem, picks)

    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="lean-finder client example")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    main(args.host, args.port)
