r"""The pipeline end to end: a database name in, `:FORMALIZES` edges out.

    python -m sinkhorn.run --database carleson                  # dry run
    python -m sinkhorn.run --database carleson --write          # write the edges
    python -m sinkhorn.run --database mydb --index carleson     # reuse an index
    python -m sinkhorn.run --database mydb --rollback           # undo a run

DRY RUN IS THE DEFAULT AND `--write` IS REQUIRED. This tool mutates a database
that other work depends on, and the edges it creates are, on the six annotated
projects, right about 64% of the time. Writing should be a decision, not an
accident.

STAGES
  1  matrices   LeanFinder embeds the statements and the declarations and returns
                the score matrices (`prepare`). Builds the index if needed.
  2  score      the leave-one-project-out GBM turns them into P(formalises) for
                every pair (`score`).
  3  transport  entropic partial OT with dustbins, solved by Sinkhorn; the
                decision is read out of the plan (`transport`).
  4  refine     energy descent with abstentions locked (`icm`).
  5  write      MERGE the surviving pairs as `:FORMALIZES` (`db`).

WHAT TO EXPECT. On the six annotated projects this configuration scores F2 0.7646
leave-one-project-out: precision 0.6376, recall 0.8054. Roughly a third of what it
proposes is wrong, and it declines to guess on about one statement in six. Those
are the numbers to carry into any downstream use. On a corpus structurally unlike
the six it can do much worse -- on `equational-theories`, whose 47k declarations
are near-identical algebraic laws, retrieval alone caps recall at 0.53 and the
pipeline scores F2 0.21. Every run prints a LABEL-FREE health check before the
write step and warns when the scores look that flat, so the case is visible in
advance. Retrieval quality itself is deliberately not reported: measuring it
needs an answer key, which the databases this tool serves generally do not have.
"""

from __future__ import annotations

import argparse
import datetime
import pathlib
import sys
import time

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sinkhorn import config, db, icm, prepare, score, transport  # noqa: E402


def log(msg=""):
    print(msg, flush=True)


#: Reference values from the six annotated projects. Both are label-free, so they
#: are computable on a database that has never been blueprinted -- which is the
#: normal case for this tool.
REF_ABSTAIN = 0.168     # fraction of statements the transport declines (pooled)
REF_ROWMAX = 0.957      # median best-score-in-row (median over the six)

#: Warn below this. The six projects span 0.876 (brownian-motion) to 0.998
#: (ergodic-theory); equational-theories, where the encoder fails, sits at 0.757.
#: 0.85 is under every good project and above the known bad one.
MIN_ROWMAX = 0.85


def health(S, seed_sets):
    """Label-free signs that retrieval has failed on this corpus.

    Retrieval quality cannot be measured without an answer key, and this tool is
    meant for databases that have none. Its FAILURE, though, has a label-free
    signature: when the encoder cannot tell the declarations apart, every row's
    best score is mediocre. On `equational-theories`, whose 47k near-identical
    algebraic laws defeat it, the median best-in-row is 0.757 against 0.876-0.998
    across the six annotated projects.

    ABSTENTION IS REPORTED BUT NOT WARNED ON, because it does not discriminate:
    brownian-motion abstains on 39.7% of statements and is a perfectly good
    project (57% of its statements are unannotated, so declining them is
    correct), while the failing corpus abstains on 37.3%. A rule keyed to
    abstention would fire on the good project and rank it worse than the bad one.

    Deliberately NOT containment@k: that needs `truth`, so it is unavailable on
    exactly the databases this tool exists to serve, and printing it would imply
    an answer key that is not there.
    """
    n = S.shape[0]
    return {"abstain": sum(1 for x in seed_sets if not x) / max(n, 1),
            "rowmax": float(np.median(S.max(axis=1)))}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--database", required=True,
                    help="Neo4j database name, on the address in .env")
    ap.add_argument("--index", default=None,
                    help="LeanFinder index name; defaults to --database, and "
                         "is built if it does not exist")
    ap.add_argument("--write", action="store_true",
                    help="actually create the :FORMALIZES edges")
    ap.add_argument("--rollback", action="store_true",
                    help="delete edges this tool created, then exit")
    ap.add_argument("--run-id", default=None,
                    help="with --rollback, restrict to one run")
    ap.add_argument("--rebuild", action="store_true",
                    help="rebuild the matrices even if they exist")
    ap.add_argument("--devices", default="mps",
                    help="device for index building (mps, cuda, cpu)")
    ap.add_argument("--limit", type=int, default=0,
                    help="write at most this many edges (0 = no limit)")
    ap.add_argument("--out", default=None,
                    help="also write the predictions to this .csv")
    a = ap.parse_args(argv)

    run_id = (a.run_id or
              f"{a.database}-{datetime.datetime.now():%Y%m%dT%H%M%S}")
    driver = db.connect()
    t0 = time.time()

    try:
        log(f"database {a.database!r}")
        info = db.check(driver, a.database)
        log(f"  {info['statements']} NaturalLanguageEntity, "
            f"{info['declarations']} LeanDeclaration")
        if info["formalizes"]:
            existing = ", ".join(f"{k or 'unlabelled'}={v}"
                                 for k, v in info["formalizes"].items())
            log(f"  existing :FORMALIZES edges -- {existing}")

        if a.rollback:
            n = db.rollback(driver, a.database, a.run_id)
            log(f"\nremoved {n} edge(s) created by this tool"
                + (f" in run {a.run_id}" if a.run_id else ""))
            return 0

        log("\n[1/5] matrices, via LeanFinder")
        index = prepare.resolve(a.database, a.index, devices=a.devices, log=log)
        prepare.bundle(a.database, index, driver, force=a.rebuild, log=log)

        log("\n[2/5] pair scorer")
        S, meta = score.matrix(
            a.database,
            progress=lambda e, n: log(f"    scored {e}/{n} statements")
            if e % 200 == 0 or e == n else None,
            corpus=index)
        log(f"  trained on {len(meta['trained_on'])} annotated project(s): "
            f"{', '.join(meta['trained_on'])}")
        if meta["held_out"]:
            log(f"  {a.database!r} is annotated and was EXCLUDED from training")
        log(f"  score matrix {S.shape[0]} x {S.shape[1]}")

        from sinkhorn._energy import data as edata
        p = edata.load(a.database)
        if (p.n_nl, p.n_fl) != S.shape:
            raise RuntimeError(f"matrix {S.shape} but project is "
                               f"({p.n_nl}, {p.n_fl})")
        log("\n[3/5] transport")
        seed_sets, _ = transport.seeds(S)
        n_seed = sum(len(x) for x in seed_sets)
        n_abst = sum(1 for x in seed_sets if not x)
        log(f"  z={config.Z} gamma={config.GAMMA} eps={config.EPS}: "
            f"{n_seed} candidate edges, {n_abst} statement(s) abstaining")

        h = health(S, seed_sets)
        log(f"  abstention {h['abstain']:.1%} (reference {REF_ABSTAIN:.0%}), "
            f"median best-in-row score {h['rowmax']:.3f} "
            f"(reference {REF_ROWMAX:.2f})")
        if h["rowmax"] < MIN_ROWMAX:
            log(f"  WARNING: median best-in-row {h['rowmax']:.3f} is below "
                f"{MIN_ROWMAX}, which no well-behaved project in the reference "
                "set reaches. The encoder is probably unable to separate these "
                "declarations, in which case the answer is often outside the "
                "shortlist entirely and no downstream stage recovers it. "
                "Inspect the proposals before writing.")

        log("\n[4/5] energy descent")
        pred = icm.refine(p, S, seed_sets)
        n_pred = sum(len(x) for x in pred)
        log(f"  {n_seed} -> {n_pred} edges "
            f"({sum(1 for x in pred if not x)} statements predict nothing)")

        rows = []
        z = np.load(REPO / "export" / f"{a.database}.npz", allow_pickle=True)
        nl_uid, nl_id, lean_name = z["nl_uid"], z["nl_id"], z["lean_name"]
        for i, cols in enumerate(pred):
            for c in cols:
                rows.append({"nl_uid": str(nl_uid[i]), "nl_id": str(nl_id[i]),
                             "lean_name": str(lean_name[c]),
                             "score": float(S[i, c])})
        rows.sort(key=lambda r: -r["score"])
        if a.limit:
            rows = rows[:a.limit]

        if a.out:
            import csv
            with open(a.out, "w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows
                                    else ["nl_uid", "nl_id", "lean_name", "score"])
                wr.writeheader()
                wr.writerows(rows)
            log(f"  predictions written to {a.out}")

        log(f"\n[5/5] {'writing' if a.write else 'DRY RUN -- not writing'} "
            f"{len(rows)} :FORMALIZES edge(s)")
        for r in rows[:5]:
            log(f"    {r['lean_name']}  ->  {r['nl_id']}   ({r['score']:.3f})")
        if len(rows) > 5:
            log(f"    ... and {len(rows) - 5} more")

        if a.write:
            n = db.write(driver, a.database, rows, run_id)
            log(f"\n  created {n} new edge(s); run_id = {run_id}")
            log(f"  undo with:  python -m sinkhorn.run --database "
                f"{a.database} --rollback --run-id {run_id}")
        else:
            log("\n  nothing was written. Re-run with --write to create them.")
        log(f"\ndone in {time.time() - t0:.0f}s")
        return 0
    finally:
        driver.close()


if __name__ == "__main__":
    raise SystemExit(main())
