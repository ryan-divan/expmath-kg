"""
Persistent lean-finder retrieval server.

Loads the model and FAISS indices once at startup, then serves search
requests over HTTP so other processes don't pay the loading cost each time.

Usage:
    python server.py

Endpoints:
    POST /search        {"inputs": str, "top_k": int, "version": str}
    POST /embed         {"text": str}
    POST /embed_by_path {"path": str, "name": str, "version": str}  # provide path and/or name (FQ name)
    POST /search_by_vector {"embedding": List[float], "top_k": int, "version": str}
    GET  /health
    GET  /versions
"""

import argparse
import json
import os

# faiss-cpu and torch each bundle their own copy of libomp.dylib on macOS;
# loading both aborts the process unless we tell OpenMP to tolerate it.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import faiss
import numpy as np
import torch
import torch.nn.functional as F

# faiss-cpu and torch/MKL each bring their own OpenMP runtime into this
# process; KMP_DUPLICATE_LIB_OK=TRUE above stops that from aborting the
# process outright, but two OpenMP runtimes racing over the same CPU threads
# can still silently corrupt results under concurrent load (observed as
# search() intermittently returning wrong/garbage scores with no error).
# FAISS's own multi-threading buys nothing at these corpus sizes (a few
# thousand vectors), so pin it to one thread to remove the second runtime's
# thread pool from the picture.
faiss.omp_set_num_threads(1)
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from transformers import AutoModel, AutoTokenizer

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_VERSION = "carleson"

VERSION_MAP = {
    "brownian-motion": ("brownian-motion.index", "brownian-motion.jsonl"),
    "carleson": ("carleson.index", "carleson.jsonl"),
    "ergodic-theory": ("ergodic-theory.index", "ergodic-theory.jsonl"),
    "flt": ("flt.index", "flt.jsonl"),
    "pfr": ("pfr.index", "pfr.jsonl"),
    "sphere-eversion": ("sphere-eversion.index", "sphere-eversion.jsonl"),
}

# ---------------------------------------------------------------------------
# Model + retrieval logic
# ---------------------------------------------------------------------------

def last_token_pool(last_hidden_states, attention_mask):
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device),
            sequence_lengths,
        ]


def get_detailed_instruct(query: str) -> str:
    return f"This is a LaTeX math statement: {query}. The following Lean statement is an intermediary result for one or more parts of the LaTeX:"


class EndpointHandler:
    def __init__(self, path: str = "."):
        data_dir = os.environ.get("DATA_DIR", path)
        self._init_model(path)
        self.indices: Dict[str, Any] = {}
        self.corpus_data: Dict[str, list] = {}
        self.path_to_docid: Dict[str, Dict[str, int]] = {}
        self.name_to_docid: Dict[str, Dict[str, int]] = {}
        for version, (index_file, jsonl_file) in VERSION_MAP.items():
            index_path = os.path.join(data_dir, index_file)
            jsonl_path = os.path.join(data_dir, jsonl_file)
            self.indices[version] = faiss.read_index(index_path)
            self.corpus_data[version] = self._load_jsonl(jsonl_path)
            self.path_to_docid[version] = {
                entry.get("path", "").replace("/", "."): docid
                for docid, entry in enumerate(self.corpus_data[version])
            }
            self.name_to_docid[version] = {
                entry.get("name", ""): docid
                for docid, entry in enumerate(self.corpus_data[version])
            }
            print(f"Loaded {version}: {len(self.corpus_data[version])} entries")

    def _load_jsonl(self, path: str) -> list:
        data = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                data.append(json.loads(line))
        return data

    def _init_model(self, path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, padding_side="left", fix_mistral_regex=True
        )
        model = AutoModel.from_pretrained(path, torch_dtype=torch.bfloat16, trust_remote_code=True)
        if model.config.pad_token_id is None:
            model.config.pad_token_id = 0
        self.device = (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        self.model = model.eval().to(self.device)
        print(f"Model loaded from {path} onto {self.device!r}")

    def _get_embeddings(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        inputs = self.tokenizer(
            texts, padding=True, truncation=True, max_length=8192, return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
        emb = last_token_pool(outputs.last_hidden_state, inputs["attention_mask"]).float()
        emb = F.normalize(emb, p=2, dim=1)
        return emb

    def embed_text(self, text: str) -> Dict[str, Any]:
        text = text.strip()
        if not text:
            return {"error": "Missing 'text' field in request."}
        instructed = get_detailed_instruct(text)
        emb = self._get_embeddings(instructed).cpu().detach().float().numpy()
        return {"embedding": emb[0].tolist()}

    def embed_by_path(
        self, version: str, path: Optional[str] = None, name: Optional[str] = None
    ) -> Dict[str, Any]:
        if version not in VERSION_MAP:
            return {"error": f"Unknown version '{version}'. Valid options: {list(VERSION_MAP.keys())}"}

        if not path and not name:
            return {"error": "Provide at least one of 'path' or 'name' (fully-qualified name)."}

        if name:
            docid = self.name_to_docid[version].get(name)
            if docid is None:
                return {"error": f"No entry found for name {name!r} in version {version!r}"}
        else:
            docid = self.path_to_docid[version].get(path)
            if docid is None:
                return {"error": f"No entry found for path {path!r} in version {version!r}"}

        vec = self.indices[version].reconstruct(int(docid))
        entry = self.corpus_data[version][docid]
        return {
            "embedding": vec.tolist(),
            "path": entry.get("path", "").replace("/", "."),
            "formal_name": entry.get("name", ""),
        }

    def _format_hits(self, version: str, docids, scores) -> list:
        corpus = self.corpus_data[version]
        results = []
        for docid, score in zip(docids, scores):
            if docid < 0:  # faiss pads with -1 when top_k exceeds the corpus size
                continue
            entry = corpus[docid]
            results.append({
                "score": float(score),
                "formal_name": entry.get("name", ""),
                "informal_name": entry.get("informal_name", ""),
                "kind": entry.get("kind", ""),
                "type": entry.get("typeFull", ""),
                "informal_description": entry.get("informal_description", ""),
                "path": entry.get("path", "").replace("/", "."),
            })
        return results

    def search_by_vector(self, embedding: List[float], top_k: int, version: str) -> Dict[str, Any]:
        if version not in VERSION_MAP:
            return {"error": f"Unknown version '{version}'. Valid options: {list(VERSION_MAP.keys())}"}

        vec = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        all_scores, all_indices = self.indices[version].search(vec, top_k)
        return {"results": self._format_hits(version, all_indices[0], all_scores[0])}

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        query = data.get("inputs", "").strip()
        if not query:
            return {"error": "Missing 'inputs' field in request."}

        top_k = data.get("top_k", 10)
        version = data.get("version", DEFAULT_VERSION)
        if version not in VERSION_MAP:
            return {"error": f"Unknown version '{version}'. Valid options: {list(VERSION_MAP.keys())}"}

        print(f"query: {query!r}, top_k: {top_k}, version: {version}")

        instructed = get_detailed_instruct(query)
        query_emb = self._get_embeddings(instructed).cpu().detach().float().numpy()

        all_scores, all_indices = self.indices[version].search(query_emb, top_k)
        return {"results": self._format_hits(version, all_indices[0], all_scores[0])}


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class SearchRequest(BaseModel):
    inputs: str
    top_k: int = 10
    version: str = DEFAULT_VERSION


class SearchResult(BaseModel):
    score: float
    formal_name: str
    informal_name: str
    kind: str
    type: str
    informal_description: str
    path: str


class SearchResponse(BaseModel):
    results: List[SearchResult]


class EmbedRequest(BaseModel):
    text: str


class EmbedResponse(BaseModel):
    embedding: List[float]


class EmbedByPathRequest(BaseModel):
    path: Optional[str] = None
    name: Optional[str] = None
    version: str = DEFAULT_VERSION


class EmbedByPathResponse(BaseModel):
    embedding: List[float]
    path: str
    formal_name: str


class SearchByVectorRequest(BaseModel):
    embedding: List[float]
    top_k: int = 10
    version: str = DEFAULT_VERSION


# ---------------------------------------------------------------------------
# App lifecycle — handler loaded once, kept alive for all requests
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    args = app.state.args
    data_dir = os.path.abspath(args.data_dir)
    os.environ["DATA_DIR"] = data_dir
    print(f"Loading handler: model_dir={args.model_dir!r}  data_dir={data_dir!r}")
    app.state.handler = EndpointHandler(args.model_dir)
    print("Handler ready — accepting requests")
    yield


app = FastAPI(title="lean-finder", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/versions")
def versions():
    return {"versions": list(VERSION_MAP.keys()), "default": DEFAULT_VERSION}


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest, request: Request):
    result = request.app.state.handler({
        "inputs": req.inputs,
        "top_k": req.top_k,
        "version": req.version,
    })
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return SearchResponse(results=result["results"])


@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest, request: Request):
    result = request.app.state.handler.embed_text(req.text)
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return EmbedResponse(embedding=result["embedding"])


@app.post("/embed_by_path", response_model=EmbedByPathResponse)
def embed_by_path(req: EmbedByPathRequest, request: Request):
    result = request.app.state.handler.embed_by_path(req.version, path=req.path, name=req.name)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return EmbedByPathResponse(**result)


@app.post("/search_by_vector", response_model=SearchResponse)
def search_by_vector(req: SearchByVectorRequest, request: Request):
    result = request.app.state.handler.search_by_vector(req.embedding, req.top_k, req.version)
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return SearchResponse(results=result["results"])


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="lean-finder retrieval server")
    parser.add_argument(
        "--model-dir",
        default="delta-lab-ai/lean-finder",
        help="Local path or HuggingFace model ID for the embedding model",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Directory containing .index and .jsonl files (relative to cwd, default: data/)",
    )
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    app.state.args = args
    uvicorn.run(app, host="0.0.0.0", port=args.port)
