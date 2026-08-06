r"""Column -> Lean declaration uid, and the source position inside it.

`export/<project>.npz` carries `lean_name`, `lean_kind` and `lean_module` per
column but not the uid, and the uid is where the source order lives:

    fl:PFR.ApproxHomPFR::decl-000007
       ^^^^^^^^^^^^^^^^    ^^^^^^^^^
       module              position of the declaration in that module's file

That trailing number is the only ordering signal available -- the matrices'
columns are sorted by `(module, name)`, which is alphabetical and says nothing
about what follows what -- so this module fetches it from Neo4j once and caches
it beside the matrices.

## The alignment that has to hold

`kg_corpus.py` writes the corpus with

    MATCH (d:LeanDeclaration) WHERE coalesce(d.is_generated, false) = false
    RETURN ... ORDER BY d.module, d.name

and `export_matrices.py` makes column *c* = corpus line *c*. Re-running that
exact query returning `uid` therefore lands uid *c* on column *c*. That is an
assumption about a query rerun months later against a possibly re-imported
database, so it is *checked* rather than trusted: :func:`fetch_order` compares
the name and module of every row against the ones in the matrix file and
refuses to write a cache unless all of them agree. A silent misalignment here
would not crash anything downstream -- it would just quietly wire each
declaration to a stranger's neighbours and make the whole graph noise.

## The gaps

Compiler-generated declarations are excluded from the corpus but still consume
positions, so the kept indices inside a module are not contiguous: on pfr only
0.70 of adjacent kept pairs differ by exactly 1, the median gap is 1 and the
90th percentile is 3. The holes are mostly a theorem's own `._simp_*` and
`.eq_*` lemmas, i.e. they belong to the declaration just before them rather
than being a jump to unrelated material. :mod:`ppr.graph` treats a gap as an
edge anyway, with an optional decay -- see there.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXPORT_DIR = os.path.join(ROOT, "export")
CACHE_DIR = os.path.join(HERE, "cache")

#: The corpus query of `lean-finder/kg_corpus.py`, returning the uid as well.
#: The WHERE and the ORDER BY must stay character-for-character what that file
#: uses, because their agreement is what makes row *c* here column *c* there.
ORDER_CYPHER = """
MATCH (d:LeanDeclaration)
WHERE coalesce(d.is_generated, false) = false
RETURN d.uid AS uid, d.name AS name, d.module AS module
ORDER BY d.module, d.name
"""


def matrix_path(project, export_dir=EXPORT_DIR):
    return os.path.join(export_dir, project + ".npz")


def cache_path(project, cache_dir=CACHE_DIR):
    return os.path.join(cache_dir, project + ".order.npz")


def parse_position(uid):
    """The trailing number of `fl:<module>::decl-000042`, or -1 if absent.

    Returns -1 rather than raising: a project whose importer wrote a different
    uid shape should be reported as a whole (`fetch_order` counts these) rather
    than dying on its first row.
    """
    if not uid:
        return -1
    tail = str(uid).rsplit("-", 1)
    if len(tail) != 2 or not tail[1].isdigit():
        return -1
    return int(tail[1])


def connect():
    """Neo4j driver, credentials from the environment or the repository .env.

    Same split as `lean-finder/kg_corpus.py`: the URI and credentials are
    machine-level and live in .env, the database is chosen per call.
    """
    try:
        import dotenv
    except ImportError:
        sys.exit("this script needs python-dotenv (pip install python-dotenv)")
    dotenv.load_dotenv(os.path.join(ROOT, ".env"))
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


def fetch_order(project, driver=None, export_dir=EXPORT_DIR):
    """Read the uids for `project`'s columns from Neo4j, checked against the matrix.

    Raises if the row count, any name or any module disagrees with
    `export/<project>.npz`. Returns a dict of arrays aligned to the columns.
    """
    data = np.load(matrix_path(project, export_dir), allow_pickle=True)
    names = [str(x) for x in data["lean_name"]]
    modules = [str(x) for x in data["lean_module"]]

    own = driver is None
    driver = driver or connect()
    try:
        with driver.session(database=project) as session:
            rows = [dict(r) for r in session.run(ORDER_CYPHER)]
    finally:
        if own:
            driver.close()

    if len(rows) != len(names):
        raise ValueError(
            f"{project}: the graph returns {len(rows)} non-generated "
            f"declarations against {len(names)} matrix columns. The database "
            f"has been re-imported since export/{project}.npz was built; "
            f"rebuild the matrix before using it.")

    bad = [(i, r["name"], names[i]) for i, r in enumerate(rows)
           if str(r["name"]) != names[i] or str(r["module"]) != modules[i]]
    if bad:
        i, got, want = bad[0]
        raise ValueError(
            f"{project}: column {i} is {want!r} in the matrix but {got!r} in "
            f"the graph ({len(bad)} of {len(rows)} columns disagree). The "
            f"corpus ordering has drifted; the uids cannot be trusted.")

    uid = np.array([str(r["uid"]) for r in rows], dtype=object)
    position = np.array([parse_position(u) for u in uid], dtype=np.int64)
    unparsed = int((position < 0).sum())
    if unparsed == len(position):
        raise ValueError(
            f"{project}: no uid ends in a number (first is {uid[0]!r}). "
            f"Source order cannot be recovered, so there is no graph to build.")
    return {"uid": uid,
            "module": np.array(modules, dtype=object),
            "name": np.array(names, dtype=object),
            "position": position,
            "unparsed": unparsed}


def load_order(project, cache_dir=CACHE_DIR, export_dir=EXPORT_DIR,
               driver=None, refresh=False):
    """`fetch_order`, cached under `ppr/cache/`. Neo4j is only needed once."""
    path = cache_path(project, cache_dir)
    if os.path.exists(path) and not refresh:
        cached = np.load(path, allow_pickle=True)
        return {"uid": cached["uid"], "module": cached["module"],
                "name": cached["name"], "position": cached["position"],
                "unparsed": int(cached["unparsed"])}
    order = fetch_order(project, driver=driver, export_dir=export_dir)
    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(path, **order)
    return order


def main():
    import argparse
    import glob

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--projects", nargs="*", default=None,
                   help="default: every matrix in export/")
    p.add_argument("--export-dir", default=EXPORT_DIR)
    p.add_argument("--cache-dir", default=CACHE_DIR)
    p.add_argument("--refresh", action="store_true", help="re-query even if cached")
    a = p.parse_args()

    projects = a.projects or [os.path.basename(x)[:-4]
                              for x in sorted(glob.glob(os.path.join(a.export_dir, "*.npz")))]
    driver = connect()
    try:
        print(f"{'project':24} {'columns':>8} {'modules':>8} {'unparsed':>9}")
        for project in projects:
            o = load_order(project, cache_dir=a.cache_dir, export_dir=a.export_dir,
                           driver=driver, refresh=a.refresh)
            print(f"{project:24} {len(o['uid']):>8} "
                  f"{len(set(o['module'].tolist())):>8} {o['unparsed']:>9}")
    finally:
        driver.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
