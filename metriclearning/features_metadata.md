# Feature construction metadata
## Informalization tool
- Invocation: `informalization.surface.render_syntax(json.loads(fl.properties.type_syntax), declaration_kind=fl.properties.kind)` -- an importable Python function, not a CLI/HTTP call.
- Input contract: a serialized `SurfaceExprRecord` JSON object (the `type_syntax` property on each FL node in this export), NOT raw Lean source text.
- Output contract: a `RenderResult` with `.text` (str, stored as `fl_nodes.informalized_text`) and `.tokens` (typed token list, not used here -- Family A tokenizes `.text` directly).
- The renderer is a deterministic static de-elaborator (no LLM call, no network, sub-millisecond per declaration) -- caching exists for idempotent reruns/auditability, not for cost control.
- Cache: single JSON file at `metriclearning/cache/informalized_cache.json`, keyed by `fl_id`, storing `{text, error}`. A single file was chosen over per-fl_id files to avoid sanitizing fl_id strings (they contain `::` and `.`) into filesystem-safe names.
- Informalize failures (0 of 100 FL nodes):
  - none

## Macro-to-symbol normalization table
See `_MACRO_MAP`, `_WRAPPER_MACRO_RE`/`_FRAC_RE`/`_SQRT_RE`, and `_QUANTIFIER_PATTERNS` in get_features.py. Built empirically from this dataset's blueprint LaTeX (Carleson project) and from the informalizer's own CORE_OPERATORS/GREEK/STANDARD_CONSTANTS tables (informalization/rules.py, informalization/latex.py), so both sides land in the same vocabulary. Project-specific custom macros (e.g. `\fp`, `\mfa`, `\scI` -- blueprint shorthand for fraktur/script letters with no unicode-derivable meaning) are deliberately left un-mapped and kept as atomic `\name` tokens; since the FL informalizer never emits these, they correctly never overlap and are not treated as noise to strip.
- Known limitation (Section 0's mandated lowercasing, step 1): case-distinguished custom macros collapse together, e.g. this dataset's `\fp` (a single tile) and `\fP` (the set of all tiles) become the same token after lowercasing. Kept as specified rather than deviating from the spec's explicit lowercase-first instruction; flagged here since it is a real, observed loss of signal.
- Known limitation: `_{...}`/`^{...}` fusion (Section 4.2 point 4/5) only fires when the brace content is whitespace-free, to avoid mis-fusing a summation/product bound clause (e.g. `\sum_{\fp\in \fP}`, which must tokenize as separate words/symbols) into one token. This correctly rules out clauses with a space, but a bound clause with no internal space, e.g. `\sum_{s=\sigma_1(x)}`, still partially fuses (observed as a `\sum_s` token) rather than staying as plain `\sum`. Harmless (no corrupted tokens) but means the same `\sum` concept sometimes tokenizes with its bound variable attached and sometimes without, depending on the source text.

## Numeric literals
Kept as bare-digit tokens. Subscript/superscript/prime braces are fused onto their base (`\sigma_{1}` -> `\sigma_1`, `a^{3}` -> `a^3`) rather than shattered, so numeric instantiations of a schema (e.g. distinguishing two FL nodes differing only in a wiggle-order constant) remain distinguishable tokens.

## Empty token-set instances (Section 4.3 division guard)
- none

## Duplicate edge ids (Section 3)
- none

## fl.dependencies project-internal resolution (Section 5.1 / 7)
- Resolved to a project-internal fl_id: 4
- Did not resolve (Mathlib/core infrastructure): 5220
- Resolved fraction: 0.1%

## Percentile normalization scope (Section 5.2)
- `nl_depcount_pct` / `fl_depcount_project_pct` are computed corpus-wide across all instances (rank/N with average-rank ties), not per-module -- this export carries no reliable domain/module tag common to both the NL and FL sides.

## nl_indeg caveat (Section 5.4)
- `nl_indeg` is identical across every instance sharing the same nl_id (e.g. all instances of a 6-way multiplicity NL node share nl_indeg=6) -- downstream clustering may partly organize by "which NL parent" rather than purely by edge quality. Not fixed in this phase.

## Directed-only columns (Section 8 non-goal)
- `diff_text` and `depcount_signeddiff` are stored for a later direction-analysis step and must not be fed into any distance computation in this or the next phase.
