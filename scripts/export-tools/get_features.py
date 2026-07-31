"""
Family C + Family A feature construction for :FORMALIZES instances.

Reads the pairs.json produced by get_pairs.py (one record per candidate
:FORMALIZES edge), deduplicates into nl_nodes/fl_nodes/edges tables,
informalizes each distinct FL node exactly once, tokenizes both the NL LaTeX
source and the FL informalized text into a comparable vocabulary, and
computes:

  Family A -- directed textual containment (c_NL_to_FL, c_FL_to_NL, and
  derived sum/diff/jaccard columns).
  Family C -- structural degree features (multiplicity, dependency counts,
  percentile ranks, cross-side diffs).
  nl_subkind / fl_kind one-hot columns -- dummy-coded from whichever values
  are actually present in the corpus (see discover_categorical_columns()),
  one dropped reference level per group.

Two informalizers are available (--informalizer):
  rules (default) -- the deterministic local `informalization` package,
                      de-elaborating each FL node's `type_syntax`.
  llm             -- scripts/lean/llm_informalize.py's Qwen3-4B + LoRA
                      adapter (final_adapter/), translating each FL node's
                      `content` (proof body stripped) into English.

This phase produces raw, unnormalized features only -- no clustering, no
metric learning, no z-scoring. See the companion metadata file written
alongside the feature table for caveats and the exact normalization
conventions used.

Usage: python get_features.py <pairs.json> [-o features.csv] [--cache-dir DIR]
                               [--informalizer {rules,llm}]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from informalization.surface import render_syntax  # noqa: E402


# ---------------------------------------------------------------------------
# Section 3: node/edge table construction
# ---------------------------------------------------------------------------

def build_tables(pairs):
    nl_nodes = {}
    fl_nodes = {}
    edges = {}
    duplicate_edge_ids = []

    for pair in pairs:
        nl_props = pair["natural_language_entity"]["properties"]
        nl_id = nl_props["id"]
        if nl_id not in nl_nodes:
            nl_nodes[nl_id] = {
                "nl_id": nl_id,
                "title": nl_props.get("title"),
                "content": nl_props.get("content", ""),
                "labels": nl_props.get("labels", []),
                "uses": nl_props.get("uses", []),
                "subkind": nl_props.get("subkind") or nl_props.get("kind"),
            }

        fl_props = pair["formal_language_entity"]["properties"]
        fl_id = fl_props["id"]
        if fl_id not in fl_nodes:
            fl_nodes[fl_id] = {
                "fl_id": fl_id,
                "name": fl_props.get("name"),
                "fqname": fl_props.get("fqname"),
                "module": fl_props.get("module"),
                "content": fl_props.get("content", ""),
                "type_syntax": fl_props.get("type_syntax"),
                "kind": fl_props.get("kind"),
                "dependency_count": fl_props.get("dependency_count", 0),
                "dependencies": fl_props.get("dependencies", []),
            }

        # Derived from (nl_id, fl_id) rather than the FORMALIZES relationship's
        # own Neo4j elementId: elementId embeds the database's internal UUID,
        # which is reassigned whenever a database is dropped/recreated (e.g. a
        # re-import), silently orphaning every instance_id recorded elsewhere
        # (label_triplets.py's/classify_formalizes.py's output). nl_id/fl_id
        # are already stable content-derived properties (see nl_props["id"]/
        # fl_props["id"] above), so this pairing is stable across re-imports.
        edge_id = f"{nl_id}::{fl_id}"
        if edge_id in edges:
            duplicate_edge_ids.append(edge_id)
        edges[edge_id] = {
            "instance_id": edge_id,
            "nl_id": nl_id,
            "fl_id": fl_id,
            # carried straight from get_pairs.py -- already computed per the
            # subgraph group that produced this instance, kept unnormalized
            # here so a later phase can normalize against the totals below.
            "fl_dependency_indegree": pair.get("fl_dependency_indegree"),
            "fl_dependency_outdegree": pair.get("fl_dependency_outdegree"),
            "fl_group_size": pair.get("fl_group_size"),
            "nl_contains_indegree": pair.get("nl_contains_indegree"),
            "nl_contains_outdegree": pair.get("nl_contains_outdegree"),
            "nl_contains_node_count": pair.get("nl_contains_node_count"),
        }

    nl_label_to_id = {}
    for nl_id, nl in nl_nodes.items():
        for label in nl["labels"]:
            nl_label_to_id[label] = nl_id

    fl_name_to_id = {fl["name"]: fl_id for fl_id, fl in fl_nodes.items() if fl["name"]}
    fl_fqname_to_id = {fl["fqname"]: fl_id for fl_id, fl in fl_nodes.items() if fl["fqname"]}

    return nl_nodes, fl_nodes, edges, nl_label_to_id, fl_name_to_id, fl_fqname_to_id, duplicate_edge_ids


# ---------------------------------------------------------------------------
# Section 4.1: informalize once per distinct fl_id, cached to a single file
# ---------------------------------------------------------------------------
#
# The renderer (informalization.surface.render_syntax) is a deterministic
# static de-elaborator over already-serialized type_syntax JSON -- not an
# LLM call, so there is no per-call cost/latency to amortize. A single JSON
# cache file is used anyway (per the spec's caching requirement) so reruns
# are idempotent and auditable; a single file also sidesteps sanitizing
# fl_id strings (they contain "::" and ".") into filesystem-safe names,
# which per-fl_id files would require.

def load_informalized_cache(cache_path):
    if cache_path.exists():
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_informalized_cache(cache_path, cache):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


def render_rules(fl):
    """Deterministic renderer: informalization.surface.render_syntax over
    the FL node's type_syntax."""
    raw_type_syntax = fl.get("type_syntax")
    if not raw_type_syntax:
        return "", "missing type_syntax property"
    try:
        parsed = json.loads(raw_type_syntax) if isinstance(raw_type_syntax, str) else raw_type_syntax
        result = render_syntax(parsed, declaration_kind=fl.get("kind"))
        return result.text, None
    except Exception as exc:  # noqa: BLE001 -- any renderer failure is a data-quality flag, not a crash
        return "", f"{type(exc).__name__}: {exc}"


def render_rules_batch(fls):
    return [render_rules(fl) for fl in fls]


def make_llm_render_batch_fn():
    """LLM renderer: scripts/lean/llm_informalize.py's fine-tuned Qwen3-4B
    + LoRA adapter, over each FL node's raw `content` (statement only, proof
    stripped). Imported lazily so the rules-only path never requires
    torch/transformers/peft. Generates a whole chunk in one batched
    model.generate() call -- ~10s/item sequentially on an M4 Max for this 4B
    model, far more than GPU-batching amortizes the per-call overhead to."""
    lean_scripts_dir = REPO_ROOT / "scripts" / "lean"
    if str(lean_scripts_dir) not in sys.path:
        sys.path.insert(0, str(lean_scripts_dir))
    from llm_informalize import informalize_statements_batch  # noqa: E402

    def render_llm_batch(fls):
        valid = [(i, fl["content"]) for i, fl in enumerate(fls) if fl.get("content")]
        results_by_idx = {}
        if valid:
            idxs, contents = zip(*valid)
            try:
                texts = informalize_statements_batch(list(contents))
                for i, text in zip(idxs, texts):
                    results_by_idx[i] = (text, None)
            except Exception as exc:  # noqa: BLE001 -- any generation failure is a data-quality flag, not a crash
                error = f"{type(exc).__name__}: {exc}"
                for i in idxs:
                    results_by_idx[i] = ("", error)
        return [results_by_idx.get(i, ("", "missing content property")) for i in range(len(fls))]

    return render_llm_batch


def informalize_fl_nodes(fl_nodes, cache, render_batch_fn, cache_path, batch_size=8):
    failures = {}
    pending = []
    for fl_id, fl in fl_nodes.items():
        if fl_id in cache:
            fl["informalized_text"] = cache[fl_id]["text"]
            if cache[fl_id].get("error"):
                failures[fl_id] = cache[fl_id]["error"]
        else:
            pending.append((fl_id, fl))

    for start in range(0, len(pending), batch_size):
        chunk = pending[start:start + batch_size]
        results = render_batch_fn([fl for _, fl in chunk])
        for (fl_id, fl), (text, error) in zip(chunk, results):
            fl["informalized_text"] = text
            cache[fl_id] = {"text": text, "error": error}
            if error:
                failures[fl_id] = error
        if pending:
            # Saved after every chunk, not just at the end, so a crash/interrupt
            # partway through a long LLM run doesn't lose already-generated text.
            save_informalized_cache(cache_path, cache)
            print(f"informalized {min(start + batch_size, len(pending))}/{len(pending)}", file=sys.stderr)

    return failures


# ---------------------------------------------------------------------------
# Section 4.2: shared tokenization
# ---------------------------------------------------------------------------

_BLUEPRINT_SCAFFOLD_RE = re.compile(
    r"\\begin\{[^}]*\}(?:\[[^\]]*\])?"
    r"|\\end\{[^}]*\}"
    r"|\\label\{[^}]*\}"
    r"|\\lean\{[^}]*\}"
    r"|\\uses\{[^}]*\}"
    r"|\\leanok\b"
)

# Ordinary prepositions/articles/etc. Deliberately excludes logical
# connectives (and/or/not), quantifier placeholders, and "if"/"then"/
# "assuming" -- those are structurally load-bearing per spec Section 4.2
# point 3.
_STOPWORDS = {
    "a", "an", "the", "of", "on", "at", "by", "with", "as", "to", "from",
    "into", "upon", "is", "are", "was", "were", "be", "been", "being",
    "has", "have", "had", "let", "we", "this", "that", "these", "those",
    "which", "who", "whom", "its", "it", "so",
}

# Whole-word match on _STOPWORDS -- \b boundaries so "the" doesn't also
# strip the "the" inside e.g. "theorem". Applied to both NL and FL text in
# tokenize() below (not gated on `source`), before BPE encoding, since
# stopwords are ordinary words on both sides of the informalized/latex
# divide.
_STOPWORD_RE = re.compile(
    r"\b(?:" + "|".join(sorted(_STOPWORDS, key=len, reverse=True)) + r")\b"
)

# Subword tokenization via the trained BPE tokenizer shipped with
# final_adapter/ (Qwen3's byte-level BPE vocab) rather than a hand-rolled
# word/regex tokenizer -- both sides land in the same learned subword
# vocabulary, which degrades gracefully on LaTeX punctuation, Greek letters,
# and unseen identifiers alike (byte-level BPE has no out-of-vocabulary
# tokens) instead of requiring a hand-maintained macro table.
_BPE_TOKENIZER_PATH = REPO_ROOT / "final_adapter" / "tokenizer.json"
_bpe_tokenizer = None


def _get_bpe_tokenizer():
    global _bpe_tokenizer
    if _bpe_tokenizer is None:
        from tokenizers import Tokenizer

        _bpe_tokenizer = Tokenizer.from_file(str(_BPE_TOKENIZER_PATH))
    return _bpe_tokenizer


def tokenize(text, source):
    text = text.lower()

    if source == "latex":
        text = _BLUEPRINT_SCAFFOLD_RE.sub(" ", text)

    text = _STOPWORD_RE.sub(" ", text)

    tokens = _get_bpe_tokenizer().encode(text).tokens

    return set(tokens)


# ---------------------------------------------------------------------------
# Section 4.3-4.4: directed containment + diagnostic jaccard
# ---------------------------------------------------------------------------

def containment_features(t_nl, t_fl):
    if not t_nl or not t_fl:
        return {
            "c_NL_to_FL": float("nan"),
            "c_FL_to_NL": float("nan"),
            "sum_text": float("nan"),
            "diff_text": float("nan"),
            "absdiff_text": float("nan"),
            "jaccard_text": float("nan"),
        }, True

    intersection = len(t_nl & t_fl)
    c_nl_to_fl = intersection / len(t_nl)
    c_fl_to_nl = intersection / len(t_fl)
    diff_text = c_nl_to_fl - c_fl_to_nl
    union = len(t_nl | t_fl)

    return {
        "c_NL_to_FL": c_nl_to_fl,
        "c_FL_to_NL": c_fl_to_nl,
        "sum_text": c_nl_to_fl + c_fl_to_nl,
        "diff_text": diff_text,
        "absdiff_text": abs(diff_text),
        "jaccard_text": intersection / union if union else float("nan"),
    }, False


# ---------------------------------------------------------------------------
# Section 5: structural / degree features
# ---------------------------------------------------------------------------

def rank_percentile(values):
    """rank/N with average-rank tie handling (matches scipy.stats.rankdata)."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return [r / n for r in ranks]


def compute_structural_features(edges, nl_nodes, fl_nodes, fl_name_to_id, fl_fqname_to_id):
    nl_indeg = {}
    fl_indeg = {}
    for edge in edges.values():
        nl_indeg.setdefault(edge["nl_id"], set()).add(edge["fl_id"])
        fl_indeg.setdefault(edge["fl_id"], set()).add(edge["nl_id"])
    nl_indeg = {k: len(v) for k, v in nl_indeg.items()}
    fl_indeg = {k: len(v) for k, v in fl_indeg.items()}

    resolved_count = 0
    unresolved_count = 0
    fl_depcount_project = {}
    for fl_id, fl in fl_nodes.items():
        project_deps = 0
        for dep_name in fl["dependencies"]:
            if dep_name in fl_name_to_id or dep_name in fl_fqname_to_id:
                project_deps += 1
                resolved_count += 1
            else:
                unresolved_count += 1
        fl_depcount_project[fl_id] = project_deps

    nl_depcount = {nl_id: len(nl["uses"]) for nl_id, nl in nl_nodes.items()}

    instance_ids = list(edges.keys())
    nl_depcount_values = [nl_depcount[edges[i]["nl_id"]] for i in instance_ids]
    fl_depcount_project_values = [fl_depcount_project[edges[i]["fl_id"]] for i in instance_ids]
    nl_depcount_pct_values = rank_percentile(nl_depcount_values)
    fl_depcount_project_pct_values = rank_percentile(fl_depcount_project_values)

    per_instance = {}
    for idx, instance_id in enumerate(instance_ids):
        edge = edges[instance_id]
        nl_id, fl_id = edge["nl_id"], edge["fl_id"]

        nl_dc_pct = nl_depcount_pct_values[idx]
        fl_dc_pct = fl_depcount_project_pct_values[idx]
        n_indeg = nl_indeg[nl_id]
        f_indeg = fl_indeg[fl_id]

        per_instance[instance_id] = {
            "nl_indeg": n_indeg,
            "fl_indeg": f_indeg,
            "indeg_ratio": min(n_indeg, f_indeg) / max(n_indeg, f_indeg),
            "indeg_ratio_raw": f_indeg / n_indeg,
            "nl_depcount": nl_depcount[nl_id],
            "fl_depcount_total": fl_nodes[fl_id]["dependency_count"],
            "fl_depcount_project": fl_depcount_project[fl_id],
            "nl_depcount_pct": nl_dc_pct,
            "fl_depcount_project_pct": fl_dc_pct,
            "depcount_absdiff": abs(nl_dc_pct - fl_dc_pct),
            "depcount_signeddiff": nl_dc_pct - fl_dc_pct,
        }

    dependency_resolution_stats = {"resolved": resolved_count, "unresolved": unresolved_count}
    return per_instance, dependency_resolution_stats


# ---------------------------------------------------------------------------
# Section 5.5: kind/subkind one-hot columns
# ---------------------------------------------------------------------------
#
# nl_subkind and fl_kind are low-cardinality categoricals (Lean's elaborator
# only emits a handful of `kind` values; blueprint environments similarly
# come from a small controlled vocabulary), so they're one-hot encoded
# directly into the feature table rather than pre-learning an embedding for
# them -- a linear Mahalanobis metric over one-hot columns already lets
# metric_learning.py's full (non-diagonal) M learn a per-(nl_subkind,
# fl_kind) interaction weight, which is exactly the signal that matters
# (e.g. nl_subkind=definition paired with fl_kind=theorem is a very
# different situation than nl_subkind=corollary paired with fl_kind=theorem,
# even though neither pair is textually "equal").
#
# The vocabulary is discovered from the corpus at hand, not hardcoded, so a
# newly-added dataset's kinds show up with no code change here. One value
# per group (the alphabetically-first) is left as the dropped reference
# level, standard dummy-coding practice to keep the design matrix full rank.

def discover_categorical_columns(nl_nodes, fl_nodes):
    nl_subkind_values = sorted({nl["subkind"] for nl in nl_nodes.values() if nl.get("subkind") is not None})
    fl_kind_values = sorted({fl["kind"] for fl in fl_nodes.values() if fl.get("kind") is not None})

    reference_levels = {
        "nl_subkind": nl_subkind_values[0] if nl_subkind_values else None,
        "fl_kind": fl_kind_values[0] if fl_kind_values else None,
    }
    # drop the reference level from each group -- it's implicitly represented
    # by all of that group's dummy columns being 0.
    nl_subkind_dummy_values = nl_subkind_values[1:]
    fl_kind_dummy_values = fl_kind_values[1:]
    return nl_subkind_dummy_values, fl_kind_dummy_values, reference_levels


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

BASE_OUTPUT_COLUMNS = [
    "instance_id", "nl_id", "fl_id",
    "nl_indeg", "fl_indeg", "indeg_ratio", "indeg_ratio_raw",
    "nl_depcount", "fl_depcount_total", "fl_depcount_project",
    "nl_depcount_pct", "fl_depcount_project_pct",
    "depcount_absdiff", "depcount_signeddiff",
    "c_NL_to_FL", "c_FL_to_NL", "sum_text", "absdiff_text", "diff_text", "jaccard_text",
    # extra raw columns carried from get_pairs.py, kept for future normalization
    "fl_dependency_indegree", "fl_dependency_outdegree", "fl_group_size",
    "nl_contains_indegree", "nl_contains_outdegree", "nl_contains_node_count",
]


def build_feature_table(pairs, cache_path, render_batch_fn, batch_size=8):
    (
        nl_nodes, fl_nodes, edges,
        nl_label_to_id, fl_name_to_id, fl_fqname_to_id,
        duplicate_edge_ids,
    ) = build_tables(pairs)

    cache = load_informalized_cache(cache_path)
    informalize_failures = informalize_fl_nodes(fl_nodes, cache, render_batch_fn, cache_path, batch_size=batch_size)
    save_informalized_cache(cache_path, cache)

    nl_tokens = {nl_id: tokenize(nl["content"], "latex") for nl_id, nl in nl_nodes.items()}
    fl_tokens = {fl_id: tokenize(fl["informalized_text"], "informalized") for fl_id, fl in fl_nodes.items()}

    structural, dependency_resolution_stats = compute_structural_features(
        edges, nl_nodes, fl_nodes, fl_name_to_id, fl_fqname_to_id
    )

    nl_subkind_values, fl_kind_values, categorical_reference_levels = discover_categorical_columns(nl_nodes, fl_nodes)
    nl_subkind_columns = [f"nl_subkind_{v}" for v in nl_subkind_values]
    fl_kind_columns = [f"fl_kind_{v}" for v in fl_kind_values]

    rows = []
    empty_token_instances = []
    missing_nl_subkind = 0
    missing_fl_kind = 0
    for instance_id, edge in edges.items():
        text_features, is_empty = containment_features(nl_tokens[edge["nl_id"]], fl_tokens[edge["fl_id"]])
        if is_empty:
            empty_token_instances.append(instance_id)

        nl_subkind = nl_nodes[edge["nl_id"]].get("subkind")
        fl_kind = fl_nodes[edge["fl_id"]].get("kind")
        if nl_subkind is None:
            missing_nl_subkind += 1
        if fl_kind is None:
            missing_fl_kind += 1

        row = {
            "instance_id": instance_id,
            "nl_id": edge["nl_id"],
            "fl_id": edge["fl_id"],
            **structural[instance_id],
            **text_features,
            "fl_dependency_indegree": edge["fl_dependency_indegree"],
            "fl_dependency_outdegree": edge["fl_dependency_outdegree"],
            "fl_group_size": edge["fl_group_size"],
            "nl_contains_indegree": edge["nl_contains_indegree"],
            "nl_contains_outdegree": edge["nl_contains_outdegree"],
            "nl_contains_node_count": edge["nl_contains_node_count"],
            **{col: int(nl_subkind == v) for v, col in zip(nl_subkind_values, nl_subkind_columns)},
            **{col: int(fl_kind == v) for v, col in zip(fl_kind_values, fl_kind_columns)},
        }
        rows.append(row)

    caveats = {
        "duplicate_edge_ids": duplicate_edge_ids,
        "empty_token_instances": empty_token_instances,
        "informalize_failures": informalize_failures,
        "dependency_resolution_stats": dependency_resolution_stats,
        "num_nl_nodes": len(nl_nodes),
        "num_fl_nodes": len(fl_nodes),
        "num_instances": len(edges),
        "categorical_reference_levels": categorical_reference_levels,
        "nl_subkind_columns": nl_subkind_columns,
        "fl_kind_columns": fl_kind_columns,
        "missing_nl_subkind_count": missing_nl_subkind,
        "missing_fl_kind_count": missing_fl_kind,
    }
    columns = BASE_OUTPUT_COLUMNS + nl_subkind_columns + fl_kind_columns
    return rows, caveats, columns


def write_feature_table(rows, out_path, columns):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_metadata(caveats, cache_path, out_path, informalizer):
    if informalizer == "llm":
        tool_lines = [
            "# Feature construction metadata\n",
            "## Informalization tool\n",
            "- Invocation: `scripts/lean/llm_informalize.py:informalize_statement(fl.properties.content)` -- "
            "a fine-tuned Qwen/Qwen3-4B-Instruct-2507 + LoRA adapter (`final_adapter/`, trained with trl/SFT), "
            "not a deterministic renderer.\n",
            "- Input contract: the FL node's raw `content` source text, with the proof body stripped at the "
            "first top-level `:=` (see `strip_proof_body`) -- NOT `type_syntax`, which the rules informalizer "
            "uses instead.\n",
            "- Output contract: the model's raw decoded generation (str, stored as `fl_nodes.informalized_text`), "
            "greedy-decoded (`do_sample=False`) for reproducibility across reruns given an unchanged prompt/model.\n",
            "- Runs as local inference (MPS/CUDA/CPU, no external API call) but is orders of magnitude slower "
            "than the rules renderer per declaration -- caching exists for both idempotency AND cost/latency "
            "control here, unlike the rules path.\n",
            f"- Cache: single JSON file at `{cache_path}`, keyed by `fl_id`, storing `{{text, error}}`. A single "
            "file was chosen over per-fl_id files to avoid sanitizing fl_id strings (they contain `::` and `.`) "
            "into filesystem-safe names.\n",
            f"- Informalize failures ({len(caveats['informalize_failures'])} of {caveats['num_fl_nodes']} FL nodes):\n",
        ]
    else:
        tool_lines = [
            "# Feature construction metadata\n",
            "## Informalization tool\n",
            "- Invocation: `informalization.surface.render_syntax(json.loads(fl.properties.type_syntax), "
            "declaration_kind=fl.properties.kind)` -- an importable Python function, not a CLI/HTTP call.\n",
            "- Input contract: a serialized `SurfaceExprRecord` JSON object (the `type_syntax` property on "
            "each FL node in this export), NOT raw Lean source text.\n",
            "- Output contract: a `RenderResult` with `.text` (str, stored as `fl_nodes.informalized_text`) "
            "and `.tokens` (typed token list, not used here -- Family A tokenizes `.text` directly).\n",
            "- The renderer is a deterministic static de-elaborator (no LLM call, no network, sub-millisecond "
            "per declaration) -- caching exists for idempotent reruns/auditability, not for cost control.\n",
            f"- Cache: single JSON file at `{cache_path}`, keyed by `fl_id`, storing `{{text, error}}`. A single "
            "file was chosen over per-fl_id files to avoid sanitizing fl_id strings (they contain `::` and `.`) "
            "into filesystem-safe names.\n",
            f"- Informalize failures ({len(caveats['informalize_failures'])} of {caveats['num_fl_nodes']} FL nodes):\n",
        ]
    lines = tool_lines
    for fl_id, error in caveats["informalize_failures"].items():
        lines.append(f"  - `{fl_id}`: {error}\n")
    if not caveats["informalize_failures"]:
        lines.append("  - none\n")

    lines += [
        "\n## Tokenizer\n",
        "`tokenize()` in get_features.py: lowercase, then subword-tokenize with the trained BPE tokenizer "
        "shipped in `final_adapter/tokenizer.json` (Qwen3's byte-level BPE vocab, loaded via the `tokenizers` "
        "library) -- no hand-rolled word/regex tokenizer or bespoke LaTeX-macro-to-symbol mapping. Byte-level "
        "BPE has no out-of-vocabulary tokens, so LaTeX punctuation, Greek letters, and unseen identifiers all "
        "degrade gracefully into learned subword pieces instead of requiring a hand-maintained macro table. "
        "`\\begin{...}`/`\\end{...}`/`\\label{...}`/`\\lean{...}`/`\\uses{...}`/`\\leanok` scaffolding markup is "
        "stripped first via `_BLUEPRINT_SCAFFOLD_RE` since it's structural, not content. A whole-word stopword "
        "list (`_STOPWORDS`/`_STOPWORD_RE`) is then stripped from both the NL and FL text before BPE encoding -- "
        "ordinary prepositions/articles/etc. only; logical connectives (and/or/not), quantifier placeholders, "
        "and if/then/assuming are deliberately kept since they're structurally load-bearing.\n",
        "- Known limitation: overlap is measured at the subword level, so a relation written as a LaTeX macro "
        "on one side (`\\leq`) and as prose on the other only overlaps to the extent their BPE encodings "
        "share subword pieces -- containment/jaccard scores are lower-bound estimates of semantic overlap, not "
        "exact matches.\n",
        "\n## Empty token-set instances (Section 4.3 division guard)\n",
    ]
    if caveats["empty_token_instances"]:
        for instance_id in caveats["empty_token_instances"]:
            lines.append(f"- `{instance_id}`\n")
    else:
        lines.append("- none\n")

    lines += [
        "\n## Duplicate edge ids (Section 3)\n",
    ]
    if caveats["duplicate_edge_ids"]:
        for edge_id in caveats["duplicate_edge_ids"]:
            lines.append(f"- `{edge_id}`\n")
    else:
        lines.append("- none\n")

    resolved = caveats["dependency_resolution_stats"]["resolved"]
    unresolved = caveats["dependency_resolution_stats"]["unresolved"]
    total = resolved + unresolved
    pct = (resolved / total * 100) if total else float("nan")
    lines += [
        "\n## fl.dependencies project-internal resolution (Section 5.1 / 7)\n",
        f"- Resolved to a project-internal fl_id: {resolved}\n",
        f"- Did not resolve (Mathlib/core infrastructure): {unresolved}\n",
        f"- Resolved fraction: {pct:.1f}%\n",
        "\n## Percentile normalization scope (Section 5.2)\n",
        "- `nl_depcount_pct` / `fl_depcount_project_pct` are computed corpus-wide across all instances "
        "(rank/N with average-rank ties), not per-module -- this export carries no reliable domain/module "
        "tag common to both the NL and FL sides.\n",
        "\n## nl_indeg caveat (Section 5.4)\n",
        "- `nl_indeg` is identical across every instance sharing the same nl_id (e.g. all instances of a "
        "6-way multiplicity NL node share nl_indeg=6) -- downstream clustering may partly organize by "
        "\"which NL parent\" rather than purely by edge quality. Not fixed in this phase.\n",
        "\n## Directed-only columns (Section 8 non-goal)\n",
        "- `diff_text` and `depcount_signeddiff` are stored for a later direction-analysis step and must "
        "not be fed into any distance computation in this or the next phase.\n",
        "\n## nl_subkind / fl_kind one-hot columns\n",
        "- Discovered dynamically from this corpus (`discover_categorical_columns()`), not hardcoded -- a "
        "newly-added dataset's kinds/subkinds appear as new columns with no code change.\n",
        f"- `nl_subkind` dummy columns ({len(caveats['nl_subkind_columns'])}): "
        f"{', '.join(caveats['nl_subkind_columns']) or 'none'}\n",
        f"- `fl_kind` dummy columns ({len(caveats['fl_kind_columns'])}): "
        f"{', '.join(caveats['fl_kind_columns']) or 'none'}\n",
        f"- Dropped reference level (implicitly all-zero across that group's dummy columns): "
        f"nl_subkind=`{caveats['categorical_reference_levels']['nl_subkind']}`, "
        f"fl_kind=`{caveats['categorical_reference_levels']['fl_kind']}`\n",
        f"- Instances with no nl_subkind property (encoded as all-zero, indistinguishable from the "
        f"reference level): {caveats['missing_nl_subkind_count']}\n",
        f"- Instances with no fl_kind property (encoded as all-zero, indistinguishable from the "
        f"reference level): {caveats['missing_fl_kind_count']}\n",
    ]

    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Path to pairs.json (get_pairs.py output)")
    parser.add_argument("-o", "--output", help="Path to write the feature table CSV (default: features.csv next to input)")
    parser.add_argument("--metadata", help="Path to write the metadata/caveats file (default: features_metadata.md next to input)")
    parser.add_argument("--cache-dir", help="Directory for the informalized-text cache (default: cache/ next to input)")
    parser.add_argument(
        "--informalizer", choices=["rules", "llm"], default="rules",
        help="rules (default): deterministic informalization/ package over type_syntax. "
        "llm: scripts/lean/llm_informalize.py's fine-tuned Qwen3-4B + LoRA adapter over content.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=8,
        help="Nodes generated per model.generate() call for --informalizer llm (default: 8). Ignored by rules.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    out_path = Path(args.output) if args.output else input_path.parent / "features.csv"
    metadata_path = Path(args.metadata) if args.metadata else input_path.parent / "features_metadata.md"
    cache_dir = Path(args.cache_dir) if args.cache_dir else input_path.parent / "cache"
    cache_filename = "informalized_cache.json" if args.informalizer == "rules" else "informalized_cache_llm.json"
    cache_path = cache_dir / cache_filename

    render_batch_fn = render_rules_batch if args.informalizer == "rules" else make_llm_render_batch_fn()

    with open(input_path, encoding="utf-8") as f:
        pairs = json.load(f)

    rows, caveats, columns = build_feature_table(pairs, cache_path, render_batch_fn, batch_size=args.batch_size)
    write_feature_table(rows, out_path, columns)
    write_metadata(caveats, cache_path, metadata_path, args.informalizer)

    print(f"Wrote {len(rows)} instance rows to {out_path}", file=sys.stderr)
    print(f"Wrote metadata to {metadata_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
