"""
Family C + Family A feature construction for :FORMALIZES instances.

Reads the pairs.json produced by get_pairs.py (one record per candidate
:FORMALIZES edge), deduplicates into nl_nodes/fl_nodes/edges tables,
informalizes each distinct FL node's type_syntax exactly once via the local
`informalization` package, tokenizes both the NL LaTeX source and the FL
informalized text into a comparable vocabulary, and computes:

  Family A -- directed textual containment (c_NL_to_FL, c_FL_to_NL, and
  derived sum/diff/jaccard columns).
  Family C -- structural degree features (multiplicity, dependency counts,
  percentile ranks, cross-side diffs).

This phase produces raw, unnormalized features only -- no clustering, no
metric learning, no z-scoring. See the companion metadata file written
alongside the feature table for caveats and the exact normalization
conventions used.

Usage: python get_features.py <pairs.json> [-o features.csv] [--cache-dir DIR]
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

        edge_id = pair["formalizes_edge"]["id"]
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
        with open(cache_path) as f:
            return json.load(f)
    return {}


def save_informalized_cache(cache_path, cache):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


def informalize_fl_nodes(fl_nodes, cache):
    failures = {}
    for fl_id, fl in fl_nodes.items():
        if fl_id in cache:
            fl["informalized_text"] = cache[fl_id]["text"]
            if cache[fl_id].get("error"):
                failures[fl_id] = cache[fl_id]["error"]
            continue

        raw_type_syntax = fl.get("type_syntax")
        text = ""
        error = None
        if not raw_type_syntax:
            error = "missing type_syntax property"
        else:
            try:
                parsed = json.loads(raw_type_syntax) if isinstance(raw_type_syntax, str) else raw_type_syntax
                result = render_syntax(parsed, declaration_kind=fl.get("kind"))
                text = result.text
            except Exception as exc:  # noqa: BLE001 -- any renderer failure is a data-quality flag, not a crash
                error = f"{type(exc).__name__}: {exc}"

        fl["informalized_text"] = text
        cache[fl_id] = {"text": text, "error": error}
        if error:
            failures[fl_id] = error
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

_QUANTIFIER_PATTERNS = [
    (re.compile(r"\\forall\b"), " \u2200 "),
    (re.compile(r"\bfor all\b"), " \u2200 "),
    (re.compile(r"\bfor every\b"), " \u2200 "),
    (re.compile(r"\\exists\b"), " \u2203 "),
    (re.compile(r"\bthere exists a unique\b"), " \u2203! "),
    (re.compile(r"\bthere (?:exists|is some|are some)\b"), " \u2203 "),
    (re.compile(r"\bif and only if\b"), " iff "),
    (re.compile(r"\\iff\b"), " iff "),
    (re.compile(r"\\Leftrightarrow\b"), " iff "),
]

# LaTeX macro -> canonical replacement, applied to both sides so overlap is
# measured in a shared vocabulary. Chosen empirically from this dataset's
# blueprint content and the informalizer's own CORE_OPERATORS/GREEK tables
# (informalization/rules.py, informalization/latex.py) -- extend as new
# macros show up. Word-valued replacements (and/or/not) match the literal
# English words the informalizer emits for And/Or/Not.
_MACRO_MAP = {
    "le": "\u2264", "leq": "\u2264", "ge": "\u2265", "geq": "\u2265",
    "ne": "\u2260", "neq": "\u2260",
    "in": "\u2208", "notin": "\u2209",
    "subset": "\u2286", "subseteq": "\u2286", "supset": "\u2287", "supseteq": "\u2287",
    "cup": "\u222a", "bigcup": "\u222a", "cap": "\u2229", "bigcap": "\u2229",
    "setminus": "\u2216",
    "emptyset": "\u2205", "varnothing": "\u2205",
    "to": "\u2192", "rightarrow": "\u2192", "implies": "\u2192",
    "land": "and", "wedge": "and", "lor": "or", "vee": "or",
    "lnot": "not", "neg": "not",
    "cdot": "cdot", "times": "cdot", "mid": "\u2223", "vert": "\u2223",
    "prime": "prime",
}

# Wrapper macros whose argument is kept, not discarded (e.g. \mathcal{D} ->
# tokens "mathcal" and "d"). Applied in a bounded loop so one level of
# nesting (e.g. \overline{\mathbb{R}}) resolves innermost-first.
_WRAPPER_MACRO_RE = re.compile(
    r"\\(mathbb|mathcal|mathfrak|mathbf|mathrm|mathsf|mathtt|overline|tilde|hat|bar|dot|text)\{([^{}]*)\}"
)
_FRAC_RE = re.compile(r"\\frac\{([^{}]*)\}\{([^{}]*)\}")
_SQRT_RE = re.compile(r"\\sqrt(?:\[[^\]]*\])?\{([^{}]*)\}")

# Fuse subscript/superscript/prime braces onto their base so they survive as
# one token per Section 4.2 point 4/5 (e.g. \sigma_{1} -> \sigma_1, a^{3} ->
# a^3) instead of being shattered by the final split. Content is restricted
# to whitespace-free runs so this only fires on identifier-style subscripts,
# not on a summation/product bound clause like \sum_{\fp\in \fP} (which
# contains a space and must tokenize as separate words/symbols, not fuse
# into one nonsense token). A trailing space is always emitted so dropping
# the closing brace never glues the fused token onto whatever followed it
# in the source (e.g. "T_{\fp} f(x)" with no space before "T").
_SUBSUP_BRACE_RE = re.compile(r"([_^])\{([^{}\s]*)\}")
_PRIME_RE = re.compile(r"([A-Za-z0-9}])'")

_OPERATOR_CHARS = "=<>+\\-*/\u2264\u2265\u2260\u2208\u2209\u2286\u2287\u222a\u2229\u2216\u2205\u2200\u2203\u2192\u2194\u2223"
# Fused subscript/superscript suffix content is alphanumeric (subscripts are
# frequently numeric, e.g. \sigma_1, B_3), not letters-only.
_SUBSCRIPT_SUFFIX = r"(?:[_^][^\W_]+)*"
_FINAL_TOKEN_RE = re.compile(
    r"\\[a-zA-Z!]+" + _SUBSCRIPT_SUFFIX +
    r"|[^\W\d_]+" + _SUBSCRIPT_SUFFIX +
    r"|\d+"
    r"|[" + re.escape(_OPERATOR_CHARS) + r"]"
)

# Ordinary prepositions/articles/etc. Deliberately excludes logical
# connectives (and/or/not), quantifier placeholders, and "if"/"then"/
# "assuming" -- those are structurally load-bearing per the informalizer's
# own phrasing and per spec Section 4.2 point 3.
_STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "by", "with", "as", "to", "from",
    "into", "onto", "upon", "is", "are", "was", "were", "be", "been", "being",
    "has", "have", "had", "let", "we", "this", "that", "these", "those",
    "which", "who", "whom", "its", "it", "such", "then", "so",
}


def _unwrap_macros(text):
    for _ in range(4):
        new_text = _WRAPPER_MACRO_RE.sub(lambda m: f" {m.group(1)} {m.group(2)} ", text)
        new_text = _FRAC_RE.sub(lambda m: f" frac {m.group(1)} {m.group(2)} ", new_text)
        new_text = _SQRT_RE.sub(lambda m: f" sqrt {m.group(1)} ", new_text)
        if new_text == text:
            break
        text = new_text
    return text


def _apply_macro_map(text):
    def repl(m):
        name = m.group(1)
        return f" {_MACRO_MAP[name]} " if name in _MACRO_MAP else m.group(0)

    return re.sub(r"\\([a-zA-Z]+)", repl, text)


def tokenize(text, source):
    text = text.lower()

    if source == "latex":
        text = _BLUEPRINT_SCAFFOLD_RE.sub(" ", text)

    for pattern, replacement in _QUANTIFIER_PATTERNS:
        text = pattern.sub(replacement, text)

    text = _unwrap_macros(text)
    text = _apply_macro_map(text)
    text = _PRIME_RE.sub(r"\1_prime", text)
    text = _SUBSUP_BRACE_RE.sub(lambda m: f"{m.group(1)}{m.group(2)} ", text)

    tokens = _FINAL_TOKEN_RE.findall(text)

    if source == "informalized":
        tokens = [t for t in tokens if t not in _STOPWORDS]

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
# Orchestration
# ---------------------------------------------------------------------------

OUTPUT_COLUMNS = [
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


def build_feature_table(pairs, cache_path):
    (
        nl_nodes, fl_nodes, edges,
        nl_label_to_id, fl_name_to_id, fl_fqname_to_id,
        duplicate_edge_ids,
    ) = build_tables(pairs)

    cache = load_informalized_cache(cache_path)
    informalize_failures = informalize_fl_nodes(fl_nodes, cache)
    save_informalized_cache(cache_path, cache)

    nl_tokens = {nl_id: tokenize(nl["content"], "latex") for nl_id, nl in nl_nodes.items()}
    fl_tokens = {fl_id: tokenize(fl["informalized_text"], "informalized") for fl_id, fl in fl_nodes.items()}

    structural, dependency_resolution_stats = compute_structural_features(
        edges, nl_nodes, fl_nodes, fl_name_to_id, fl_fqname_to_id
    )

    rows = []
    empty_token_instances = []
    for instance_id, edge in edges.items():
        text_features, is_empty = containment_features(nl_tokens[edge["nl_id"]], fl_tokens[edge["fl_id"]])
        if is_empty:
            empty_token_instances.append(instance_id)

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
    }
    return rows, caveats


def write_feature_table(rows, out_path):
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_metadata(caveats, cache_path, out_path):
    lines = [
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
    for fl_id, error in caveats["informalize_failures"].items():
        lines.append(f"  - `{fl_id}`: {error}\n")
    if not caveats["informalize_failures"]:
        lines.append("  - none\n")

    lines += [
        "\n## Macro-to-symbol normalization table\n",
        "See `_MACRO_MAP`, `_WRAPPER_MACRO_RE`/`_FRAC_RE`/`_SQRT_RE`, and `_QUANTIFIER_PATTERNS` in "
        "get_features.py. Built empirically from this dataset's blueprint LaTeX (Carleson project) and "
        "from the informalizer's own CORE_OPERATORS/GREEK/STANDARD_CONSTANTS tables (informalization/"
        "rules.py, informalization/latex.py), so both sides land in the same vocabulary. Project-specific "
        "custom macros (e.g. `\\fp`, `\\mfa`, `\\scI` -- blueprint shorthand for fraktur/script letters with "
        "no unicode-derivable meaning) are deliberately left un-mapped and kept as atomic `\\name` tokens; "
        "since the FL informalizer never emits these, they correctly never overlap and are not treated as "
        "noise to strip.\n",
        "- Known limitation (Section 0's mandated lowercasing, step 1): case-distinguished custom macros "
        "collapse together, e.g. this dataset's `\\fp` (a single tile) and `\\fP` (the set of all tiles) "
        "become the same token after lowercasing. Kept as specified rather than deviating from the spec's "
        "explicit lowercase-first instruction; flagged here since it is a real, observed loss of signal.\n",
        "- Known limitation: `_{...}`/`^{...}` fusion (Section 4.2 point 4/5) only fires when the brace "
        "content is whitespace-free, to avoid mis-fusing a summation/product bound clause (e.g. "
        "`\\sum_{\\fp\\in \\fP}`, which must tokenize as separate words/symbols) into one token. This "
        "correctly rules out clauses with a space, but a bound clause with no internal space, e.g. "
        "`\\sum_{s=\\sigma_1(x)}`, still partially fuses (observed as a `\\sum_s` token) rather than staying "
        "as plain `\\sum`. Harmless (no corrupted tokens) but means the same `\\sum` concept sometimes "
        "tokenizes with its bound variable attached and sometimes without, depending on the source text.\n",
        "\n## Numeric literals\n",
        "Kept as bare-digit tokens. Subscript/superscript/prime braces are fused onto their base "
        "(`\\sigma_{1}` -> `\\sigma_1`, `a^{3}` -> `a^3`) rather than shattered, so numeric instantiations "
        "of a schema (e.g. distinguishing two FL nodes differing only in a wiggle-order constant) remain "
        "distinguishable tokens.\n",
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
    ]

    with open(out_path, "w") as f:
        f.writelines(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Path to pairs.json (get_pairs.py output)")
    parser.add_argument("-o", "--output", help="Path to write the feature table CSV (default: features.csv next to input)")
    parser.add_argument("--metadata", help="Path to write the metadata/caveats file (default: features_metadata.md next to input)")
    parser.add_argument("--cache-dir", help="Directory for the informalized-text cache (default: cache/ next to input)")
    args = parser.parse_args()

    input_path = Path(args.input)
    out_path = Path(args.output) if args.output else input_path.parent / "features.csv"
    metadata_path = Path(args.metadata) if args.metadata else input_path.parent / "features_metadata.md"
    cache_dir = Path(args.cache_dir) if args.cache_dir else input_path.parent / "cache"
    cache_path = cache_dir / "informalized_cache.json"

    with open(input_path) as f:
        pairs = json.load(f)

    rows, caveats = build_feature_table(pairs, cache_path)
    write_feature_table(rows, out_path)
    write_metadata(caveats, cache_path, metadata_path)

    print(f"Wrote {len(rows)} instance rows to {out_path}", file=sys.stderr)
    print(f"Wrote metadata to {metadata_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
