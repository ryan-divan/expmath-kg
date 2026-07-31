"""Query a lean-finder index in process. No server, no faiss required.

`server.py` exposes retrieval over HTTP. This is the same retrieval as a plain
object, for downstream code that wants it in-process — no uvicorn, no port, and
one model load shared across as many queries as you like.

    from search import Searcher

    s = Searcher.load("carleson")                      # data/carleson.{index,jsonl}
    for hit in s.search("the Carleson operator is bounded on L^2", top_k=5):
        print(f"{hit['score']:.4f}  {hit['formal_name']}")

    s.batch_search(["...", "..."], top_k=10)           # one encoder pass for many

or from the command line:

    python search.py carleson "a bound on the maximal function"
    python search.py carleson --verify                 # re-embed and check the index
    python search.py carleson --dump-vectors data/carleson.npz
    python search.py carleson "..." --vectors data/carleson.npz   # no faiss at all

DELIBERATELY SELF-CONTAINED. This module imports neither `server.py` (which would
pull in FastAPI and uvicorn) nor `build_index.py` (which imports faiss at module
scope, defeating the faiss-free path below). The three conventions it needs are
restated here, each marked with where it came from.

Restating them is safe only because `--verify` exists: it re-embeds rows of a
shipped index and compares against the stored vectors, so if the document format
or the pooling ever drifts from what built the index, the check fails loudly
rather than the retrieval quietly degrading. Run it after any transformers
upgrade.

Indices are found on disk rather than through a registry: `carleson` means
`data/carleson.index` beside `data/carleson.jsonl`. Adding a corpus needs no code
change, which is the point when you are building your own.
"""

import argparse
import glob
import json
import os
import sys
import time

# faiss-cpu and torch each bundle their own libomp.dylib on macOS; loading both
# aborts unless OpenMP is told to tolerate it. Must precede either import.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

MODEL_ID = "delta-lab-ai/lean-finder"
MAX_LENGTH = 8192
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------
# The three conventions, restated from their sources. See the module docstring
# for why they are copied rather than imported, and `--verify` for the check
# that keeps them honest.
# --------------------------------------------------------------------------

def format_entry(obj):
    """Document side. Mirrors `build_index.py:format_entry`.

    A Python-repr lookalike, NOT JSON, and unescaped upstream — so unescaped
    here. Quoting it properly would produce different bytes and different
    vectors, which is the one thing this must not do.
    """
    g = lambda f: str(obj.get(f))
    return ("{'formal_name': '" + g("name") +
            "', 'kind': '" + g("kind") +
            "', 'type': '" + g("typeFull") +
            "', 'docstring': '" + g("docString") + "'}")


def get_detailed_instruct(query):
    """Query side. Mirrors `server.py:get_detailed_instruct`.

    Validated against the running service: embedding this string locally agrees
    with `POST /embed` at cos 0.999868 over 60 statements.
    """
    return (f"This is a LaTeX math statement: {query}. The following Lean "
            "statement is an intermediary result for one or more parts of the LaTeX:")


def last_token_pool(last_hidden_states, attention_mask):
    """Pooling. Mirrors `build_index.py:last_token_pool`."""
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    lengths = attention_mask.sum(dim=1) - 1
    return last_hidden_states[torch.arange(last_hidden_states.shape[0],
                                           device=last_hidden_states.device), lengths]


def available(data_dir=DATA_DIR):
    """Corpus names with a .jsonl in `data_dir`, whether or not an index exists."""
    out = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.jsonl"))):
        name = os.path.splitext(os.path.basename(path))[0]
        out.append((name, os.path.exists(os.path.join(data_dir, name + ".index"))))
    return out


class Searcher:
    """A loaded index plus its corpus.

    FAISS stores vectors by row number and nothing else, so an index is only
    meaningful beside the JSONL that built it: row i of the index is entry i of
    the corpus. Both are loaded together and their lengths checked, because a
    mismatched pair returns confident nonsense rather than an error.

    The model loads lazily and only for text queries — `get`, `vector_of`,
    `matrix` and `search_vector` never need it. It is ~15 GB in bf16, and on
    Apple silicon it lives in MPS unified memory, which does not appear in
    process RSS (measured: 21 GB real against 1.6 GB RSS).
    """

    def __init__(self, entries, vectors=None, index=None, device=None):
        if vectors is None and index is None:
            raise ValueError("need either vectors or a faiss index")
        n = index.ntotal if index is not None else len(vectors)
        if n != len(entries):
            raise ValueError(f"{n} vectors against {len(entries)} corpus entries — "
                             "the index and the JSONL do not belong together")
        self.entries = entries
        self.vectors = vectors
        self.index = index
        self.device = device or ("mps" if torch.backends.mps.is_available()
                                 else "cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._tokenizer = None
        self._by_name = {e.get("name", ""): i for i, e in enumerate(entries)}

    @classmethod
    def load(cls, name=None, index_path=None, corpus_path=None, vectors_path=None,
             data_dir=DATA_DIR, device=None):
        """Load by corpus name, or by explicit paths.

        `Searcher.load("carleson")` resolves data/carleson.jsonl and
        data/carleson.index. Pass `vectors_path` to use a .npz instead of the
        index, which needs no faiss.
        """
        if name:
            corpus_path = corpus_path or os.path.join(data_dir, name + ".jsonl")
            if vectors_path is None and index_path is None:
                npz = os.path.join(data_dir, name + ".npz")
                idx = os.path.join(data_dir, name + ".index")
                if os.path.exists(idx):
                    index_path = idx
                elif os.path.exists(npz):
                    vectors_path = npz
                else:
                    have = ", ".join(n for n, _ in available(data_dir)) or "none"
                    raise FileNotFoundError(
                        f"no {name}.index or {name}.npz in {data_dir} "
                        f"(corpora present: {have})")
        if not corpus_path:
            raise ValueError("need a name, or an explicit corpus_path")

        with open(corpus_path, encoding="utf-8") as handle:
            entries = [json.loads(l) for l in handle if l.strip()]

        if vectors_path:
            return cls(entries, vectors=np.load(vectors_path)["vectors"], device=device)
        try:
            import faiss
        except ImportError as exc:
            raise ImportError(
                f"reading {index_path} needs faiss. Either pip install faiss-cpu, "
                f"or build a .npz sidecar once with "
                f"`python search.py <name> --dump-vectors data/<name>.npz` on a "
                f"machine that has it, and pass --vectors thereafter.") from exc
        return cls(entries, index=faiss.read_index(index_path), device=device)

    # -- embedding --------------------------------------------------------

    def _load_model(self):
        if self._model is None:
            log(f"loading {MODEL_ID} on {self.device} ...")
            self._tokenizer = AutoTokenizer.from_pretrained(
                MODEL_ID, padding_side="left", fix_mistral_regex=True)
            self._model = AutoModel.from_pretrained(
                MODEL_ID, torch_dtype=torch.bfloat16, trust_remote_code=True
            ).eval().to(self.device)
        return self._model, self._tokenizer

    def encode(self, texts, batch_size=16):
        """Embed already-formed strings, with build_index.py's convention."""
        model, tokenizer = self._load_model()
        out = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start:start + batch_size])
            inputs = tokenizer(batch, padding=True, truncation=True,
                               max_length=MAX_LENGTH, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                hidden = model(**inputs).last_hidden_state
            pooled = last_token_pool(hidden, inputs["attention_mask"]).float()
            out.append(F.normalize(pooled, p=2, dim=1).cpu().numpy())
        return np.vstack(out).astype(np.float32)

    def embed_query(self, statement):
        return self.encode([get_detailed_instruct(statement)])[0]

    def free(self):
        """Drop the checkpoint. Worth calling explicitly given its footprint."""
        import gc
        self._model = self._tokenizer = None
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -- retrieval --------------------------------------------------------

    def search(self, statement, top_k=10):
        return self.search_vector(self.embed_query(statement), top_k=top_k)

    def batch_search(self, statements, top_k=10, batch_size=16):
        vecs = self.encode([get_detailed_instruct(s) for s in statements],
                           batch_size=batch_size)
        return [self.search_vector(v, top_k=top_k) for v in vecs]

    def search_vector(self, vector, top_k=10):
        v = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        v /= max(float(np.linalg.norm(v)), 1e-12)
        if self.index is not None:
            scores, ids = self.index.search(v, top_k)
            scores, ids = scores[0], ids[0]
        else:
            sims = self.vectors @ v[0]
            ids = np.argsort(-sims, kind="stable")[:top_k]
            scores = sims[ids]
        return [self._hit(int(i), float(s), r)
                for r, (i, s) in enumerate(zip(ids, scores))]

    # -- direct access ----------------------------------------------------

    def get(self, name):
        """Exact declaration name -> entry. No model needed."""
        i = self._by_name.get(name)
        return None if i is None else self._hit(i, 1.0, 0)

    def vector_of(self, name):
        i = self._by_name.get(name)
        if i is None:
            return None
        return self.vectors[i] if self.vectors is not None else self.index.reconstruct(i)

    def matrix(self):
        """The whole (n, dim) matrix, reconstructed from faiss if needed."""
        if self.vectors is not None:
            return self.vectors
        return np.vstack([self.index.reconstruct(i) for i in range(self.index.ntotal)])

    def _hit(self, docid, score, rank):
        e = self.entries[docid]
        return {"score": score, "rank": rank, "docid": docid,
                "formal_name": e.get("name", ""), "kind": e.get("kind", ""),
                "path": e.get("path", "").replace("/", "."),
                "typeFull": e.get("typeFull", ""),
                "docString": e.get("docString", "")}

    def __len__(self):
        return len(self.entries)


def verify(searcher, sample=64, seed=0):
    """Re-embed a sample of the corpus and compare against the stored vectors.

    This is what licenses restating the three conventions above instead of
    importing them. On data/carleson.index it reports mean ~0.9999, min ~0.9992
    — the residual is bf16 non-determinism. The mismatched control (a vector
    against the wrong row) sits near 0.19, so a genuine regression is unmissable.
    """
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(searcher), size=min(sample, len(searcher)), replace=False)
    stored = np.vstack([searcher.vector_of(searcher.entries[int(i)]["name"])
                        for i in rows])
    mine = searcher.encode([format_entry(searcher.entries[int(i)]) for i in rows])
    cos = (mine * stored).sum(axis=1)
    control = (mine * stored[rng.permutation(len(rows))]).sum(axis=1)
    return {"n": int(cos.size), "mean": float(cos.mean()), "min": float(cos.min()),
            "max": float(cos.max()), "control_mean": float(control.mean()),
            "ok": bool(cos.min() > 0.99)}


def main():
    p = argparse.ArgumentParser(
        description="Query a lean-finder index in process (no server).")
    p.add_argument("name", nargs="?", help="corpus name, e.g. carleson")
    p.add_argument("statement", nargs="?", help="natural-language statement")
    p.add_argument("--index", help="explicit .index path")
    p.add_argument("--corpus", help="explicit .jsonl path")
    p.add_argument("--vectors", help="a .npz of the same matrix (no faiss needed)")
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--json", action="store_true")
    p.add_argument("--list", action="store_true", help="list corpora in the data dir")
    p.add_argument("--verify", action="store_true",
                   help="re-embed a sample and compare against the stored vectors")
    p.add_argument("--sample", type=int, default=64)
    p.add_argument("--dump-vectors", metavar="PATH",
                   help="write the matrix to a .npz for faiss-free querying")
    args = p.parse_args()

    if args.list:
        for name, has_index in available(args.data_dir):
            print(f"  {name:24s} {'index' if has_index else 'corpus only'}")
        return 0
    if not (args.name or args.corpus):
        p.error("give a corpus name (see --list), or --corpus with --index/--vectors")

    s = Searcher.load(name=args.name, index_path=args.index, corpus_path=args.corpus,
                      vectors_path=args.vectors, data_dir=args.data_dir)
    log(f"{len(s)} declarations indexed")

    if args.dump_vectors:
        np.savez(args.dump_vectors, vectors=s.matrix(),
                 names=np.array([e.get("name", "") for e in s.entries], dtype=object))
        log(f"wrote {args.dump_vectors}")

    if args.verify:
        r = verify(s, sample=args.sample)
        print(f"re-embedded {r['n']} rows")
        print(f"  cos(mine, stored)  mean {r['mean']:.6f}  min {r['min']:.6f}  "
              f"max {r['max']:.6f}")
        print(f"  mismatched control mean {r['control_mean']:.4f}")
        print("  OK" if r["ok"] else "  FAILED: min cosine below 0.99")
        return 0 if r["ok"] else 1

    if not args.statement:
        if args.dump_vectors:
            return 0
        p.error("give a statement to search for, or pass --verify / --dump-vectors")

    hits = s.search(args.statement, top_k=args.top_k)
    if args.json:
        print(json.dumps(hits, indent=2, ensure_ascii=False))
        return 0
    print()
    for h in hits:
        print(f"{h['rank'] + 1:2d}. {h['score']:.4f}  {h['formal_name']}")
        print(f"     {h['kind']}  {h['path']}")
        body = " ".join(h["typeFull"].split())
        print(f"     {body[:150]}{'...' if len(body) > 150 else ''}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
