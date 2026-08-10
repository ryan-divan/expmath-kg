"""Load one project's bipartite NL/FL graph out of ``export/<project>.npz``.

The npz is the Neo4j knowledge graph flattened to arrays by
``lean-finder/export_matrices.py``: rows are ``NaturalLanguageEntity`` statement
nodes in document order, columns are non-generated ``LeanDeclaration`` nodes in
corpus order, ``cos`` is the LeanFinder embedding cross product and ``truth``
holds each row's ``\\lean{}`` annotations resolved to column indices.

``truth`` is loaded here and carried on :class:`Project`, but nothing in this
package reads it outside :mod:`energy.metrics`.  Every quantity the model uses
is available on a blueprint that has no annotations at all.

Two structural facts about the column order are used and are worth stating,
because both are properties of how the corpus was written rather than of Lean:

* columns are **grouped by module** -- each module's declarations occupy one
  contiguous block (checked at load time by :func:`module_blocks`);
* within a module they are **sorted by name**, so two adjacent columns usually
  share a name stem (``cocycle_add`` next to ``cocycle_one``).

So "column ``c`` and column ``c+1``" means "same file, neighbouring names",
which is exactly the relation that holds between the two or three declarations
that jointly formalise one statement.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Vendored copy: this file sits at `sinkhorn/_energy/`, one level deeper
#: than the original `energy/`, so the repository root is parents[2].
EXPORT_DIR = Path(__file__).resolve().parents[2] / "export"

#: Projects to develop against.  Held-out sets are named explicitly on the CLI.
DEV_PROJECTS = ("ergodic-theory", "brownian-motion")

#: Excluded from ``--all`` by default.  Both are still runnable by name via
#: ``--projects``; they are off the pooled figures, not off the disk.
#:
#: * ``localic-caratheodory`` -- 30 annotated statements, all of truth-set size
#:   1, so one edge moves any rate by 0.033.
#: * ``equational-theories`` -- the cosine top-20 contains only 40.7% of its true
#:   edges, against 79-100% everywhere else.  Nothing downstream of the shortlist
#:   can recover an edge that was never in it, so its score measures the
#:   retriever and not the assignment, and pooling it in prices a broken
#:   retrieval as if it were a hard matching problem.
EXCLUDED = ("localic-caratheodory", "equational-theories")


@dataclass
class Project:
    """One project's bipartite graph, plus the answer key for scoring only."""

    name: str
    cos: np.ndarray          # (n_nl, n_fl) float32 embedding cosine
    nl_kind: np.ndarray      # (n_nl,) 'lemma' | 'definition' | ...
    nl_uses: list            # (n_nl,) list of blueprint \uses labels
    nl_labels: list          # (n_nl,) list of \label{} names this row defines
    fl_name: np.ndarray      # (n_fl,) fully qualified declaration name
    fl_kind: np.ndarray      # (n_fl,) 'theorem' | 'def' | ...
    fl_module: np.ndarray    # (n_fl,) module the declaration lives in
    truth: list              # (n_nl,) column indices -- EVALUATION ONLY

    @property
    def n_nl(self) -> int:
        return self.cos.shape[0]

    @property
    def n_fl(self) -> int:
        return self.cos.shape[1]

    @property
    def annotated(self) -> np.ndarray:
        """Rows with a non-empty answer key -- the only rows that can be scored.

        A row with no ``\\lean{}`` has an *unknown* true edge set, not an empty
        one, so counting our predictions for it as false positives would be
        wrong.  Prediction still runs on every row; scoring restricts to these.
        """
        return np.array([len(t) > 0 for t in self.truth], dtype=bool)


def available() -> list[str]:
    """Project names with an export, minus :data:`EXCLUDED`, sorted."""
    names = sorted(p.stem for p in EXPORT_DIR.glob("*.npz"))
    return [n for n in names if n not in EXCLUDED]


def load(name: str, export_dir: Path | None = None) -> Project:
    """Read ``export/<name>.npz`` into a :class:`Project`."""
    path = (export_dir or EXPORT_DIR) / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"no export for {name!r} at {path}")
    z = np.load(path, allow_pickle=True)
    return Project(
        name=name,
        cos=np.ascontiguousarray(z["cos"], dtype=np.float32),
        nl_kind=z["nl_kind"],
        nl_uses=[list(u) for u in z["nl_uses"]],
        nl_labels=[list(l) for l in z["nl_labels"]],
        fl_name=z["lean_name"],
        fl_kind=z["lean_kind"],
        fl_module=z["lean_module"],
        truth=[np.asarray(t, dtype=np.int64) for t in z["truth"]],
    )


# --------------------------------------------------------------------------
# candidate sets
# --------------------------------------------------------------------------

def candidates(p: Project, k: int) -> np.ndarray:
    """The ``k`` highest-cosine columns per row, best first.  Shape ``(n_nl, k)``.

    Restricting the variables to a per-row shortlist is what makes the energy
    tractable: the full problem has ``n_nl * n_fl`` binaries (up to 11M here),
    the restricted one has ``n_nl * k``.  It costs whatever recall lies beyond
    rank ``k``; :func:`ceiling` reports that loss so it is never silent.
    """
    k = min(k, p.n_fl)
    # argpartition then sort the k survivors -- O(n_fl) rather than O(n_fl log n_fl).
    part = np.argpartition(-p.cos, kth=k - 1, axis=1)[:, :k]
    rows = np.arange(p.n_nl)[:, None]
    order = np.argsort(-p.cos[rows, part], axis=1)
    return np.ascontiguousarray(part[rows, order])


def ceiling(p: Project, cand: np.ndarray) -> float:
    """Recall attainable given ``cand`` -- the fraction of true edges shortlisted."""
    hit = tot = 0
    for i, t in enumerate(p.truth):
        if len(t) == 0:
            continue
        tot += len(t)
        hit += len(set(t.tolist()) & set(cand[i].tolist()))
    return hit / tot if tot else float("nan")


# --------------------------------------------------------------------------
# row scores
# --------------------------------------------------------------------------

def zscore(p: Project, cand: np.ndarray) -> np.ndarray:
    """Row-standardised cosine on the candidate set, ``(n_nl, k)``.

    A raw cosine is not comparable across rows -- a long generic statement sits
    at a different scale from a short specific one -- so a single global
    threshold on ``cos`` cannot transfer between projects, let alone between
    rows.  Standardising against the row's *full* distribution over all
    declarations (not just the shortlist, which is all top hits and would have
    an inflated mean) makes "how far above this statement's own background is
    this declaration" the unit this module works in.
    """
    mu = p.cos.mean(axis=1, keepdims=True)
    sd = p.cos.std(axis=1, keepdims=True)
    sd = np.maximum(sd, 1e-6)
    rows = np.arange(p.n_nl)[:, None]
    return ((p.cos[rows, cand] - mu) / sd).astype(np.float32)


def gap(z: np.ndarray) -> np.ndarray:
    """Each candidate's shortfall behind its row's best, rescaled to ``[0, 1]``.

        gap[i, s] = (z[i, 0] - z[i, s]) / (z[i, 0] - z[i, k-1])

    ``gap[:, 0]`` is 0 and ``gap[:, k-1]`` is 1 by construction, so this is the
    quantity the energy's threshold is written against.

    The z-score alone is *not* enough to make a threshold transfer.  Measured on
    the two dev projects, the mean rank-1 z is 4.95 on ergodic-theory and 4.14 on
    brownian-motion, and the mean rank-20 z is 3.19 against 2.72: a constant that
    keeps four candidates on one keeps eleven on the other.  Every constant here
    is therefore relative to *this row's own* best and spread, which is the only
    form that means the same thing in two projects -- and the only form that can
    express the thing the model actually needs to say, which is not "this
    declaration is good" but "this declaration is nearly as good as the best
    one, so the statement may well need both".
    """
    top = z[:, :1]
    spread = np.maximum(top - z[:, -1:], 1e-6)
    return ((top - z) / spread).astype(np.float32)


def reverse_gap(p: Project, cand: np.ndarray) -> np.ndarray:
    """The same margin read down the columns instead of across the rows.

        reverse_gap[i, c] = how far statement ``i`` falls behind the best
        *statement* for declaration ``c``, in that column's own units,
        saturating at 1.

    :func:`gap` asks "of all declarations, how good is ``c`` for statement
    ``i``".  This asks the other question a matching has to answer: "of all
    statements, how good is ``i`` for declaration ``c``".  A declaration that
    genuinely formalises statement ``i`` should rank ``i`` first; a declaration
    that merely sits next to it in the same file -- same topic, same vocabulary,
    high cosine -- has a blueprint statement of its *own* and ranks that one
    first.  Nothing in the forward direction can tell those apart, because both
    look like "a very similar declaration".

    Saturating at 1 rather than continuing is deliberate: past the column's
    top-``k`` statements the exact rank carries no information -- the declaration
    simply is not about this statement -- and letting the value grow would make
    one distant candidate dominate the energy.
    """
    k = min(cand.shape[1], p.n_nl)
    mu = p.cos.mean(axis=0, keepdims=True)
    sd = np.maximum(p.cos.std(axis=0, keepdims=True), 1e-6)
    colz = (p.cos - mu) / sd
    top = -np.partition(-colz, kth=k - 1, axis=0)[:k]      # column-wise top k
    best, kth = top.max(axis=0), top.min(axis=0)
    spread = np.maximum(best - kth, 1e-6)
    rows = np.arange(p.n_nl)[:, None]
    rg = (best[cand] - colz[rows, cand]) / spread[cand]
    return np.clip(rg, 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------
# the kind prior
# --------------------------------------------------------------------------

#: Blueprint environments that assert something, against Lean declaration kinds.
_DEFINITIONAL_NL = {"definition", "def", "notation", "convention", "abbreviation"}
_DEFINITIONAL_FL = {"def", "abbrev", "structure", "inductive", "class", "instance",
                    "classInductive", "opaque", "noncomputable def"}


def kind_agreement(p: Project, cand: np.ndarray) -> np.ndarray:
    """``1.0`` where the NL environment and the Lean kind are both definitional
    or both assertional, else ``0.0``.  Shape ``(n_nl, k)``.

    A blueprint ``definition`` is formalised by a Lean ``def`` and a ``lemma`` by
    a ``theorem``; the embedding reads two pieces of prose and has no idea.  This
    is a label-free tilt available on any blueprint.
    """
    nl_def = np.array([str(k).lower() in _DEFINITIONAL_NL for k in p.nl_kind])
    fl_def = np.array([str(k).lower() in _DEFINITIONAL_FL for k in p.fl_kind])
    agree = nl_def[:, None] == fl_def[cand]
    return agree.astype(np.float32)


# --------------------------------------------------------------------------
# FL-FL structure
# --------------------------------------------------------------------------

def module_blocks(p: Project) -> dict[str, tuple[int, int]]:
    """``module -> (start, stop)`` column range.  Raises if a module is split.

    A non-contiguous module would mean the column order is not the corpus order
    this package assumes, and every adjacency below would be measuring nothing.
    """
    blocks: dict[str, tuple[int, int]] = {}
    start = 0
    mods = p.fl_module
    for c in range(1, len(mods) + 1):
        if c == len(mods) or mods[c] != mods[start]:
            m = str(mods[start])
            if m in blocks:
                raise ValueError(f"{p.name}: module {m!r} occupies two column blocks")
            blocks[m] = (start, c)
            start = c
    return blocks


_TOKEN = re.compile(r"[A-Za-z][a-z0-9]*|[0-9]+")


def name_tokens(name: str) -> frozenset[str]:
    """Lowercased identifier tokens of a declaration name, namespace dropped.

    ``MeasureTheory.cocycle_add'`` -> ``{'cocycle', 'add'}``.
    """
    tail = str(name).rsplit(".", 1)[-1]
    return frozenset(t.lower() for t in _TOKEN.findall(tail))


def fl_affinity(p: Project, cand: np.ndarray, *, window: int = 4) -> "Affinity":
    """Build the FL--FL affinity ``A(c, d) in [0, 1]`` used by both quadratic terms.

    Only pairs that can ever appear together in a term are needed, so this is
    computed lazily per pair rather than as an ``n_fl x n_fl`` matrix (which is
    2.3 GB on equational-theories).

    Three additive channels, each cheap and each label-free:

    * **adjacency** -- same module and ``|c - d| <= window``, decaying as
      ``1 - (|c-d|-1)/window``.  Because the corpus is module-grouped and
      name-sorted, this fires on exactly the "``foo``, ``foo_aux``, ``foo'``"
      runs that a single statement gets split across.
    * **module** -- same module at all, a weak floor.
    * **name** -- Jaccard overlap of the two names' tokens.

    They are summed and clipped to ``[0, 1]``; the sum is deliberate, so a pair
    that is adjacent *and* shares a name stem scores above one that is only one
    of the two.
    """
    return Affinity(
        module=np.asarray(p.fl_module),
        tokens=[name_tokens(n) for n in p.fl_name],
        window=window,
    )


@dataclass
class Affinity:
    module: np.ndarray
    tokens: list
    window: int

    def __call__(self, c: int, d: int) -> float:
        if c == d:
            return 0.0
        same_module = self.module[c] == self.module[d]
        a = 0.0
        if same_module:
            a += 0.25
            gap = abs(c - d)
            if gap <= self.window:
                a += 0.75 * (1.0 - (gap - 1) / self.window)
        tc, td = self.tokens[c], self.tokens[d]
        if tc and td:
            a += 0.5 * len(tc & td) / len(tc | td)
        return min(a, 1.0)


# --------------------------------------------------------------------------
# NL-NL structure
# --------------------------------------------------------------------------

def nl_edges(p: Project) -> list[tuple[int, int]]:
    """Blueprint ``\\uses`` edges as row-index pairs ``(i, j)``, deduplicated.

    ``\\uses{foo}`` on statement ``i`` names the ``\\label{foo}`` of some earlier
    statement ``j``: the dependency structure of the *informal* document, and the
    only NL-side graph available before anything is formalised.  Edges are
    treated as undirected -- the relational term rewards two coupled statements
    landing on two coupled declarations regardless of direction.
    """
    by_label: dict[str, int] = {}
    for i, labels in enumerate(p.nl_labels):
        for lab in labels:
            by_label.setdefault(str(lab), i)
    out: set[tuple[int, int]] = set()
    for i, uses in enumerate(p.nl_uses):
        for lab in uses:
            j = by_label.get(str(lab))
            if j is not None and j != i:
                out.add((i, j) if i < j else (j, i))
    return sorted(out)
