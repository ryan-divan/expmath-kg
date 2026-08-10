r"""Export an NL-by-Lean score matrix per project, as cosine and reciprocal ranks.

`kg_corpus.py` exports the *formal* side of a Neo4j knowledge graph -- the
declarations that become a searchable index. This is the other side: it reads the
*natural-language* statements out of the same graph, embeds them as queries, and
writes the full cross product against the project's index.

    python export_matrices.py                          # every corpus in data/
    python export_matrices.py --projects pfr carleson
    python export_matrices.py --out ../export
    python export_matrices.py --verify                 # check the text convention

So the whole path from a database to a matrix is:

    python kg_corpus.py      --database carleson --out data/carleson.jsonl
    python build_index.py    --inputs data/carleson.jsonl \
                             --outputs data/carleson.index --devices mps
    python export_matrices.py --projects carleson       # -> ../export/carleson.npz

## The two axes

**Rows** are `NaturalLanguageEntity` nodes whose `subkind` is a mathematical
assertion: theorem, lemma, corollary, proposition, definition, and the rest of
:data:`MATH_KINDS`. `proof`, `section`, `equation`, `align`, `itemize` and the
other display and structural environments are excluded -- an `equation` node is a
fragment of the statement above it, not a statement. Ordered by node id, which is
document order.

**Columns** are the corpus lines, read from `data/<project>.jsonl` rather than
re-queried from the graph. That file is this directory's own export under
`kg_corpus.py`'s default `is_generated = false` filter, and its line count
matches a fresh count of non-generated `LeanDeclaration` nodes on all eight
databases. Reading it rather than the graph is what makes **column c = corpus
line c = index row c** true by construction rather than by luck: a FAISS index
carries no names, so a matrix built against a differently-ordered declaration
list is silently wrong -- plausible numbers, near-random retrieval.

Compiler-generated declarations stay excluded for `kg_corpus.py`'s reason: they
render to the same text as the theorem that produced them, so they contribute
duplicate vectors and make the top hit a coin flip between a theorem and its own
`.eq_1` lemma.

## What is embedded

Rows go through the **query** encoder (`get_detailed_instruct`), columns through
the **document** encoder (`format_entry`). The asymmetry is the model's, not a
choice here; cosine is only meaningful across it because that is how the pair was
trained and how `search.py` retrieves. Document vectors are the shipped ones,
read from the index -- not re-embedded.

The query text is the node's raw `content` with the formalisation answer removed
and its cross-references left in. See the convention section below.

## The three score matrices

`cos` is the inner product of the L2-normalised vectors.

Rank is more robust than the cosine itself: a row's scale varies with how long
and how generic the statement is, so a 0.62 that is a row's best hit and a 0.62
that is its two-hundredth are not comparable numbers, while rank 1 and rank 200
are. Both directions are recorded because they ask different questions:

* `rr_forward[i, c] = 1 / rank of declaration c among all declarations, for
  statement i` -- "which declaration best matches this statement?"
* `rr_reverse[i, c] = 1 / rank of statement i among all statements, for
  declaration c` -- "of all the statements, which does this declaration
  formalise?"
* `rr_product = rr_forward * rr_reverse`, i.e. `1 / (rank_f * rank_r)`.

The product is 1.0 exactly at a mutual nearest neighbour and falls off in either
direction alone. Ties break by index order, stably, matching
`search.py:search_vector`, so a rank here equals the rank a search reports.

`truth` -- the node's ``\lean{}`` annotations resolved to column indices -- rides
along as an answer key but is never an input to a score. Several projects have no
annotations at all, and theirs is empty rather than absent.

DELIBERATELY SELF-CONTAINED, on `search.py`'s terms and for its reason: this must
keep working if `lean-finder/` is vendored on its own. It imports `search` (a
sibling here) and nothing from the analysis packages outside this directory, so
the query-side text convention is **restated** below rather than imported.
Restating is safe only because `--verify` exists to catch drift -- see there.
"""

import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# `search` is a sibling script, not an installed package, so it is only on the
# path automatically when this file is run directly. Put its directory there now
# so importing this module from elsewhere works the same way.
if HERE not in sys.path:
    sys.path.insert(0, HERE)

DATA_DIR = os.path.join(HERE, "data")
#: Default output, beside `lean-finder/` rather than inside it: the matrices are
#: a product of the whole repository, not part of the retrieval component.
OUT_DIR = os.path.join(os.path.dirname(HERE), "export")
#: Cached matrices from `neighborhood/`, read by `--verify` only, and optional.
CACHE_DIR = os.path.join(os.path.dirname(HERE), "neighborhood", "cache")

MODEL_ID = "delta-lab-ai/lean-finder"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------
# The query-side text convention, restated. See the module docstring for why it
# is copied rather than imported, and `--verify` for the check that keeps it
# honest against the matrices it has to stay comparable with.
#
# Three groups, and they are not the same kind of thing:
#
#   always removed    \lean{} \leanok \mathlibok \notready    it *is* the answer
#   kept  (default)   \label \ref \Cref \cref \eqref \autoref prose the author wrote
#   removed (default) \uses \proves \alsoIn                   dependency edges
#
# `\lean{}` names the declaration outright and the bare markers grade the
# formalisation; embedding any of them makes retrieval meaningless, so there is
# no switch to keep them.
#
# `\label{}` is the interesting one. A blueprint author writes
# `\label{estimate-x-shift}` and whoever formalises it names the declaration
# `estimate_x_shift`, so after normalising case and punctuation the label often
# *is* the answer -- on 0.726 / 0.140 / 0.663 / 0.000 of statements across
# ergodic-theory / pfr / carleson / brownian-motion, against a random-declaration
# baseline of 0.000-0.003. It is kept anyway: the correlation runs through a
# shared human naming choice rather than a machine-written annotation, and
# retrieval against a partly-formalised project genuinely sees labels. That is a
# decision about what the task is, not a claim the correlation is harmless.
# `refs=False` is the ablation, and those figures are its size.
#
# `\uses`/`\proves` carry label strings too, but they are the blueprint's
# dependency edges rather than prose -- `\uses` is a hypothesis list, not a
# sentence -- so they come out by default and survive as graph structure on the
# node. `struct=True` puts them back in the text.
# --------------------------------------------------------------------------

#: Names the answer. Always removed; the braced argument is the payload.
_ANSWER_WITH_ARG = ("lean",)
#: Grades the formalisation. Always removed; no argument.
_ANSWER_BARE = ("leanok", "mathlibok", "notready", "discussion")
#: Labels and cross-references the author wrote into the prose. Kept by default.
_REF_WITH_ARG = ("label", "ref", "Cref", "cref", "eqref", "autoref")
#: The blueprint's dependency edges. Removed by default.
_STRUCT_WITH_ARG = ("uses", "proves", "alsoIn")

_WITH_ARG = _ANSWER_WITH_ARG + _REF_WITH_ARG + _STRUCT_WITH_ARG


def _argful(commands):
    return re.compile(r"\\(?:" + "|".join(commands) + r")\s*\{[^{}]*\}")


ANSWER_ARGFUL = _argful(_ANSWER_WITH_ARG)
REF_ARGFUL = _argful(_REF_WITH_ARG)
STRUCT_ARGFUL = _argful(_STRUCT_WITH_ARG)
BARE = re.compile(r"\\(?:" + "|".join(_ANSWER_BARE) + r")\b")
#: Left behind once a command is removed from its own line.
BLANKS = re.compile(r"[ \t]+")
NEWLINES = re.compile(r"\n\s*\n\s*\n+")


def strip(text, refs=True, struct=False):
    r"""Remove the formalisation answer from a query, keep the mathematics.

    ``\lean{}`` and the status markers always go. ``refs=True`` (the default)
    keeps ``\label`` and the ``\ref``/``\Cref``/``\eqref`` family; ``refs=False``
    is the ablation that removes them. ``struct=True`` also keeps
    ``\uses``/``\proves``/``\alsoIn``, which the default removes.

    Whatever is removed goes with its braced argument. The surrounding prose and
    all mathematics are untouched. Idempotent, and safe on text that never had
    any of these.
    """
    out = ANSWER_ARGFUL.sub(" ", text)
    out = BARE.sub(" ", out)
    if not refs:
        out = REF_ARGFUL.sub(" ", out)
    if not struct:
        out = STRUCT_ARGFUL.sub(" ", out)
    out = BLANKS.sub(" ", out)
    out = NEWLINES.sub("\n\n", out)
    return out.strip()


def audit(texts):
    r"""Share of `texts` still containing each command.

    After :func:`strip` the ``lean``/``leanok``/``mathlibok``/``notready``
    entries must be 0.0, and so must ``uses``/``proves``/``alsoIn`` unless
    ``struct=True``. The ``label``/``ref`` entries are expected to be nonzero
    under the default, and 0.0 only under ``refs=False``.
    """
    pats = {c: re.compile(r"\\" + c + r"\s*\{") for c in _WITH_ARG}
    pats.update({c: re.compile(r"\\" + c + r"\b") for c in _ANSWER_BARE})
    n = max(len(texts), 1)
    return {c: sum(1 for t in texts if p.search(t)) / n for c, p in pats.items()}


# --------------------------------------------------------------------------
# The graph side
# --------------------------------------------------------------------------

#: `subkind` values that are a mathematical assertion -- a blueprint's
#: `\begin{...}` environment name, lowercased. Entries beyond those observed are
#: listed so a project using them is picked up without a code change; unused ones
#: cost nothing. The `-intro` suffix marks the lead-in paragraph of a numbered
#: environment and is matched by stripping it, not by listing every combination.
MATH_KINDS = frozenset((
    "theorem", "lemma", "corollary", "proposition", "definition", "axiom",
    "conjecture", "claim", "fact", "example", "remark", "observation",
    "metatheorem", "metametatheorem", "notation", "convention", "assumption",
    "criterion", "problem", "question", "sublemma", "subtheorem",
))

#: Environments deliberately left out, recorded so the exclusion is reviewable
#: rather than implicit in the inclusion list.
NOT_MATH = ("proof", "section", "subsection", "chapter", "equation", "align",
            "itemize", "enumerate", "document", "abstract", "figure", "table")

QUERY_CYPHER = """
MATCH (n:NaturalLanguageEntity)
WHERE n.content IS NOT NULL AND n.subkind IS NOT NULL
RETURN n.uid        AS uid,
       n.id         AS id,
       n.subkind    AS subkind,
       n.title      AS title,
       n.content    AS content,
       n.labels     AS labels,
       n.uses       AS uses,
       n.lean_refs  AS lean_refs
ORDER BY n.id
"""


def is_math(subkind):
    """Whether a `subkind` names a mathematical assertion.

    `definition-intro` counts as `definition`. `align*` does not become `align`:
    only the `-intro` suffix is a variant of the same environment.
    """
    if not subkind:
        return False
    base = subkind.lower()
    if base.endswith("-intro"):
        base = base[: -len("-intro")]
    return base in MATH_KINDS


def connect():
    """Neo4j driver, with credentials from the environment or a .env.

    Same split as `kg_corpus.py`: NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD are
    machine-level secrets and live in .env, while the database is selected per
    call because it selects which graph is read.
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


def statements(driver, database, refs=True, struct=False):
    r"""The database's mathematical statements, document order, text cleaned.

    Nodes left empty once the annotations come off are dropped: a statement that
    was nothing but a ``\lean{}`` line has no query in it, and embedding the
    empty string would put a meaningless row in the matrix.
    """
    with driver.session(database=database) as session:
        rows = [dict(r) for r in session.run(QUERY_CYPHER)]
    out = []
    for r in rows:
        if not is_math(r.get("subkind")):
            continue
        text = strip(r["content"] or "", refs=refs, struct=struct)
        if not text.strip():
            continue
        r["text"] = text
        out.append(r)
    return out


def declarations(project, data_dir=DATA_DIR):
    """The project's corpus lines. Line *c* is column *c* is index row *c*."""
    path = os.path.join(data_dir, project + ".jsonl")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no corpus for {project!r}: {path}. Build it with "
            f"`python kg_corpus.py --database {project} --out {path}`.")
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def available(data_dir=DATA_DIR):
    """Corpora in `data_dir` that have an index, so a matrix can be built.

    Found on disk rather than through a registry, as in `search.py`: adding a
    project needs no code change here.
    """
    out = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.jsonl"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if os.path.exists(os.path.join(data_dir, name + ".index")):
            out.append(name)
    return out


# --------------------------------------------------------------------------
# Scores
# --------------------------------------------------------------------------

def ranks(sim, axis):
    """1-based rank of each entry along `axis`, best first, ties by index order.

    Stable sort on the negated scores, which is what `search.py:search_vector`
    does, so a rank here agrees with the rank a search would report.
    """
    order = np.argsort(-sim, axis=axis, kind="stable")
    out = np.empty(sim.shape, dtype=np.int32)
    seq = np.arange(1, sim.shape[axis] + 1, dtype=np.int32)
    values = seq[None, :] if axis == 1 else seq[:, None]
    np.put_along_axis(out, order, np.broadcast_to(values, sim.shape), axis=axis)
    return out


def resolve_truth(rows, names):
    r"""``\lean{}`` annotations to column indices. Returns (truth, unresolved).

    A name may occupy several corpus lines -- auto-generated variants share a
    name up to five times -- so every line carrying it is included rather than
    the first, which a `{name: line}` dict would silently collapse to.
    """
    where = {}
    for i, n in enumerate(names):
        where.setdefault(n, []).append(i)
    truth, unresolved = [], 0
    for r in rows:
        cols = set()
        for ref in (r.get("lean_refs") or []):
            hit = where.get(str(ref))
            if hit:
                cols.update(hit)
            else:
                unresolved += 1
        truth.append(np.array(sorted(cols), dtype=np.int64))
    return truth, unresolved


def _obj(values):
    arr = np.empty(len(values), dtype=object)
    arr[:] = list(values)
    return arr


def build(project, driver, searcher, out_dir=OUT_DIR, data_dir=DATA_DIR,
          batch_size=8, refs=True, struct=False, corpus=None):
    """Build and write one project's matrices. Returns a summary dict.

    `project` names the Neo4j **database** the statements come from and keys the
    output `.npz`.  `corpus` names the LeanFinder **corpus/index** the columns
    come from, and defaults to `project`.  For the blueprint projects the two
    coincide, but they need not: the mathlib databases are named `mathlib-4.28`
    while their corpus and index are `mathlib4_28_0`.  Collapsing the two is why
    a mathlib run reports "no corpus for 'mathlib-4.28'" with the corpus sitting
    on disk under its own name.
    """
    from search import get_detailed_instruct

    corpus = corpus or project
    rows = statements(driver, project, refs=refs, struct=struct)
    decls = declarations(corpus, data_dir=data_dir)
    names = [d.get("name", "") for d in decls]
    if not rows:
        raise ValueError(f"{project}: no statement matched {sorted(MATH_KINDS)}")
    if len(searcher) != len(decls):
        raise ValueError(f"{project}: index has {len(searcher)} vectors against "
                         f"{len(decls)} corpus lines in {corpus!r} -- they do "
                         f"not belong together")

    log(f"{project}: embedding {len(rows)} statements "
        f"against {len(decls)} declarations from corpus {corpus!r}")
    queries = searcher.encode([get_detailed_instruct(r["text"]) for r in rows],
                              batch_size=batch_size)
    docs = searcher.matrix().astype(np.float32)

    # Both sides are L2-normalised at encode time, so the inner product is the
    # cosine. Renormalise the document side anyway: those vectors come back
    # through faiss reconstruction, and a drifted norm would quietly rescale a
    # whole column rather than fail.
    docs /= np.maximum(np.linalg.norm(docs, axis=1, keepdims=True), 1e-12)
    cos = (queries @ docs.T).astype(np.float32)

    rank_f = ranks(cos, axis=1)          # over declarations, within a statement
    rank_r = ranks(cos, axis=0)          # over statements, within a declaration
    rr_forward = (1.0 / rank_f).astype(np.float32)
    rr_reverse = (1.0 / rank_r).astype(np.float32)
    rr_product = (rr_forward * rr_reverse).astype(np.float32)

    truth, unresolved = resolve_truth(rows, names)

    # The one invariant worth dying on: no query may still name its answer.
    leaked = {c: v for c, v in audit([r["text"] for r in rows]).items()
              if v and (c in _ANSWER_WITH_ARG or c in _ANSWER_BARE)}
    if leaked:
        raise AssertionError(f"{project}: the answer survived the strip: {leaked}")

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, project + ".npz")
    np.savez_compressed(
        path,
        cos=cos, rr_forward=rr_forward, rr_reverse=rr_reverse,
        rr_product=rr_product,
        nl_uid=_obj([r["uid"] for r in rows]),
        nl_id=_obj([r["id"] for r in rows]),
        nl_kind=_obj([r["subkind"] for r in rows]),
        nl_title=_obj([r.get("title") or "" for r in rows]),
        nl_text=_obj([r["text"] for r in rows]),
        nl_labels=_obj([list(r.get("labels") or []) for r in rows]),
        nl_uses=_obj([list(r.get("uses") or []) for r in rows]),
        nl_lean_refs=_obj([list(r.get("lean_refs") or []) for r in rows]),
        lean_name=_obj(names),
        lean_kind=_obj([d.get("kind", "") for d in decls]),
        lean_module=_obj([d.get("path", "").replace("/", ".") for d in decls]),
        truth=_obj(truth),
        project=project, model=_obj([MODEL_ID]),
        math_kinds=_obj(sorted(MATH_KINDS)),
        refs_kept=bool(refs), struct_kept=bool(struct))

    n_truth = sum(1 for t in truth if len(t))
    mb = round(os.path.getsize(path) / 1e6, 1)
    log(f"{project}: {len(rows)} x {len(decls)}  truth on {n_truth}  "
        f"unresolved {unresolved}  -> {os.path.basename(path)} ({mb} MB)")
    return {"project": project, "n_statements": len(rows),
            "n_declarations": len(decls), "with_truth": n_truth,
            "unresolved_lean_refs": unresolved, "mb": mb}


def run(projects=None, out_dir=OUT_DIR, data_dir=DATA_DIR, batch_size=8,
        refs=True, struct=False):
    from search import Searcher

    projects = projects or available(data_dir)
    if not projects:
        sys.exit(f"no corpus with an index in {data_dir} (see kg_corpus.py)")

    # One Searcher holds the model; the rest borrow it, so the ~15 GB checkpoint
    # loads once for every project rather than once each.
    host = []

    def searcher_for(project):
        s = Searcher.load(project, data_dir=data_dir)
        if host:
            s._model, s._tokenizer = host[0]._model, host[0]._tokenizer
        else:
            s._load_model()
            host.append(s)
        return s

    driver = connect()
    summaries = []
    try:
        for p in projects:
            summaries.append(build(p, driver, searcher_for(p), out_dir=out_dir,
                                   data_dir=data_dir, batch_size=batch_size,
                                   refs=refs, struct=struct))
    finally:
        driver.close()

    print(f"\n{'project':24} {'stmts':>6} {'decls':>7} {'truth':>6} {'MB':>7}")
    for s in summaries:
        print(f"{s['project']:24} {s['n_statements']:>6} {s['n_declarations']:>7} "
              f"{s['with_truth']:>6} {s['mb']:>7}")
    print(f"\nwrote {len(summaries)} files to {out_dir}")
    return 0


# --------------------------------------------------------------------------
# The check that licenses restating the text convention above
# --------------------------------------------------------------------------

def verify_queries(cache_dir=CACHE_DIR, refs=True, struct=False):
    r"""Rebuild the cached matrices' query texts from the graph and compare.

    `neighborhood/cache/canonical_<project>.npz` carries the `texts` its `sims`
    were embedded from. Running the graph's raw `content` through :func:`strip`
    must reproduce every one of them, or a matrix built here is not comparable
    with one built then and nothing downstream can be pooled across the two.

    Compared with whitespace collapsed: the removals must agree exactly, but how
    many spaces are left where a command used to be does not change which
    commands survived, and the historic pipeline joined its lines differently.

    Needs Neo4j. Skips any project with no cached matrix, which is most of them.
    """
    nows = lambda s: re.sub(r"\s+", "", str(s))
    paths = sorted(glob.glob(os.path.join(cache_dir, "canonical_*.npz")))
    if not paths:
        log(f"no cached matrices in {cache_dir}; nothing to verify against")
        return {"n": 0, "ok": True}

    driver = connect()
    total = matched = 0
    try:
        for path in paths:
            project = os.path.basename(path)[len("canonical_"):-len(".npz")]
            cached = [str(t) for t in np.load(path, allow_pickle=True)["texts"]]
            with driver.session(database=project) as session:
                raw = [r["c"] for r in session.run(
                    "MATCH (n:NaturalLanguageEntity) WHERE n.content IS NOT NULL "
                    "RETURN n.content AS c")]
            mine = {nows(strip(t, refs=refs, struct=struct)) for t in raw}
            hit = sum(1 for c in cached if nows(c) in mine)
            total += len(cached)
            matched += hit
            flag = "" if hit == len(cached) else "   <-- MISMATCH"
            print(f"  {project:24} {hit:>5} / {len(cached):<5} "
                  f"{hit / max(len(cached), 1):.4f}{flag}")
    finally:
        driver.close()

    ok = matched == total
    print(f"\nreproduced {matched}/{total} cached query texts")
    print("  OK" if ok else "  FAILED: the text convention has drifted")
    return {"n": total, "matched": matched, "ok": ok}


def main():
    p = argparse.ArgumentParser(
        description="Export an NL-by-Lean score matrix per project.")
    p.add_argument("--projects", nargs="*", default=None,
                   help="corpus names; default is every indexed corpus in --data-dir")
    p.add_argument("--out", default=OUT_DIR, help="output directory for the .npz files")
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--no-refs", action="store_true",
                   help=r"ablation: also remove \label and the \ref family")
    p.add_argument("--keep-struct", action="store_true",
                   help=r"keep \uses/\proves/\alsoIn in the query text")
    p.add_argument("--list", action="store_true",
                   help="list corpora that have an index, and exit")
    p.add_argument("--verify", action="store_true",
                   help="rebuild the cached matrices' query texts and compare")
    a = p.parse_args()

    if a.list:
        for name in available(a.data_dir):
            print("  " + name)
        return 0
    if a.verify:
        return 0 if verify_queries(refs=not a.no_refs,
                                   struct=a.keep_struct)["ok"] else 1
    return run(a.projects, out_dir=a.out, data_dir=a.data_dir,
               batch_size=a.batch_size, refs=not a.no_refs,
               struct=a.keep_struct)


if __name__ == "__main__":
    raise SystemExit(main())
