r"""Getting from a database name to the matrices the scorer needs, via LeanFinder.

Three artefacts stand between a Neo4j database and a prediction:

  1. a CORPUS, `lean-finder/data/<index>.jsonl` -- one line per non-generated
     `LeanDeclaration`, in a fixed order;
  2. an INDEX, `lean-finder/data/<index>.index` -- the FAISS index over those
     lines, embedded by LeanFinder's document encoder;
  3. a MATRIX BUNDLE, `export/<database>.npz` -- the statements read out of the
     graph, embedded by LeanFinder's *query* encoder, times the index.

`--index` names an existing (1, 2). Without it the index name defaults to the
database name, and if that corpus or index is missing it is BUILT here, which is
the expensive path: one encoder pass over every declaration.

WHY THE ORDER MATTERS AND IS ASSERTED. A FAISS index carries no names. Column `c`
of the matrix is corpus line `c` is index row `c`, and that identity holds by
construction only because the columns are read from the jsonl rather than
re-queried from the graph. A matrix built against a differently-ordered
declaration list is silently wrong -- plausible numbers, near-random retrieval --
so `export_matrices.build` refuses to run when the index and corpus lengths
disagree, and that check is kept.

NOTHING IS REIMPLEMENTED HERE. `kg_corpus`, `build_index` and
`export_matrices.build` are the shipped LeanFinder tools; this module only decides
which of them need to run and where the results go.

ONE UNAVOIDABLE COPY. The feature builder
(`scripts/blueprint_generation/gbm_v2/dense_features_a.py`) reads its matrices
from `Google Drive Download/Finalized Datasets/similarity matrices/`, while
`energy.data` reads `export/`. The bundle is written to `export/` and copied to
the other location so both agree, byte for byte.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
LF = REPO / "lean-finder"
LF_DATA = LF / "data"
EXPORT = REPO / "export"
SIM_DIR = (REPO / "Google Drive Download" / "Finalized Datasets"
           / "similarity matrices")


def _lf_path():
    if str(LF) not in sys.path:
        sys.path.insert(0, str(LF))


def corpus_path(index):
    return LF_DATA / f"{index}.jsonl"


def index_path(index):
    return LF_DATA / f"{index}.index"


def have_index(index):
    return corpus_path(index).exists() and index_path(index).exists()


def build_index(index, database, devices="mps", log=print):
    """Build the corpus and FAISS index for `database` under the name `index`."""
    LF_DATA.mkdir(parents=True, exist_ok=True)
    if not corpus_path(index).exists():
        log(f"  building corpus from database {database!r} -> "
            f"{corpus_path(index).name}")
        subprocess.run(
            [sys.executable, "kg_corpus.py", "--database", database,
             "--out", str(corpus_path(index))],
            cwd=str(LF), check=True)
    else:
        log(f"  corpus already present: {corpus_path(index).name}")
    log(f"  building FAISS index -> {index_path(index).name} "
        f"(one encoder pass over every declaration)")
    subprocess.run(
        [sys.executable, "build_index.py",
         "--inputs", str(corpus_path(index)),
         "--outputs", str(index_path(index)),
         "--devices", devices],
        cwd=str(LF), check=True)


def resolve(database, index=None, build=True, devices="mps", log=print):
    """Return the LeanFinder index name to use, building it if needed."""
    name = index or database
    if have_index(name):
        log(f"  LeanFinder index: {name} (existing)")
        return name
    if index and not build:
        raise FileNotFoundError(
            f"no LeanFinder index named {name!r} at {index_path(name)}")
    if index:
        log(f"  LeanFinder index {name!r} not found; building it")
    else:
        log(f"  no LeanFinder index for {database!r}; building one")
    build_index(name, database, devices=devices, log=log)
    if not have_index(name):
        raise RuntimeError(f"index build did not produce {index_path(name)}")
    return name


def bundle(database, index, driver, batch_size=8, force=False, log=print):
    """Ensure `export/<database>.npz` exists, building it through LeanFinder.

    Returns the path. The bundle carries the cosine and reciprocal-rank matrices,
    the statement text and identifiers, and the declaration names -- everything
    downstream needs.
    """
    _lf_path()
    out = EXPORT / f"{database}.npz"
    if out.exists() and not force:
        log(f"  matrices already built: {out.relative_to(REPO)}")
    else:
        from export_matrices import build as build_matrices
        from search import Searcher

        log(f"  loading LeanFinder index {index!r}")
        searcher = Searcher.load(index, data_dir=str(LF_DATA))
        log(f"  embedding statements from database {database!r} against "
            f"{len(searcher)} declarations")
        EXPORT.mkdir(parents=True, exist_ok=True)
        build_matrices(database, driver, searcher, out_dir=str(EXPORT),
                       data_dir=str(LF_DATA), batch_size=batch_size,
                       corpus=index)
        if not out.exists():
            raise RuntimeError(f"export_matrices did not write {out}")

    # the feature builder reads from a different directory; keep them identical
    SIM_DIR.mkdir(parents=True, exist_ok=True)
    mirror = SIM_DIR / f"{database}.npz"
    if force or not mirror.exists() or \
            mirror.stat().st_mtime < out.stat().st_mtime:
        shutil.copy2(out, mirror)
        log(f"  mirrored to {os.path.relpath(mirror, REPO)}")
    return out
