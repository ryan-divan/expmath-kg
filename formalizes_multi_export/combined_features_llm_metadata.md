# Feature construction metadata
## Informalization tool
- Invocation: `scripts/lean/llm_informalize.py:informalize_statement(fl.properties.content)` -- a fine-tuned Qwen/Qwen3-4B-Instruct-2507 + LoRA adapter (`final_adapter/`, trained with trl/SFT), not a deterministic renderer.
- Input contract: the FL node's raw `content` source text, with the proof body stripped at the first top-level `:=` (see `strip_proof_body`) -- NOT `type_syntax`, which the rules informalizer uses instead.
- Output contract: the model's raw decoded generation (str, stored as `fl_nodes.informalized_text`), greedy-decoded (`do_sample=False`) for reproducibility across reruns given an unchanged prompt/model.
- Runs as local inference (MPS/CUDA/CPU, no external API call) but is orders of magnitude slower than the rules renderer per declaration -- caching exists for both idempotency AND cost/latency control here, unlike the rules path.
- Cache: single JSON file at `formalizes_multi_export/cache/informalized_cache_llm.json`, keyed by `fl_id`, storing `{text, error}`. A single file was chosen over per-fl_id files to avoid sanitizing fl_id strings (they contain `::` and `.`) into filesystem-safe names.
- Informalize failures (0 of 937 FL nodes):
  - none

## Tokenizer
`tokenize()` in get_features.py: lowercase, then subword-tokenize with the trained BPE tokenizer shipped in `final_adapter/tokenizer.json` (Qwen3's byte-level BPE vocab, loaded via the `tokenizers` library) -- no hand-rolled word/regex tokenizer or bespoke LaTeX-macro-to-symbol mapping. Byte-level BPE has no out-of-vocabulary tokens, so LaTeX punctuation, Greek letters, and unseen identifiers all degrade gracefully into learned subword pieces instead of requiring a hand-maintained macro table. `\begin{...}`/`\end{...}`/`\label{...}`/`\lean{...}`/`\uses{...}`/`\leanok` scaffolding markup is stripped first via `_BLUEPRINT_SCAFFOLD_RE` since it's structural, not content. Stopword filtering (articles/prepositions/copulas, `_STOPWORDS`, matched after stripping BPE's leading-space marker `Ġ`) is applied only to the `informalized` side.
- Known limitation: overlap is measured at the subword level, so a relation written as a LaTeX macro on one side (`\leq`) and as prose on the other only overlaps to the extent their BPE encodings share subword pieces -- containment/jaccard scores are lower-bound estimates of semantic overlap, not exact matches.

## Empty token-set instances (Section 4.3 division guard)
- none

## Duplicate edge ids (Section 3)
- none

## fl.dependencies project-internal resolution (Section 5.1 / 7)
- Resolved to a project-internal fl_id: 466
- Did not resolve (Mathlib/core infrastructure): 37787
- Resolved fraction: 1.2%

## Percentile normalization scope (Section 5.2)
- `nl_depcount_pct` / `fl_depcount_project_pct` are computed corpus-wide across all instances (rank/N with average-rank ties), not per-module -- this export carries no reliable domain/module tag common to both the NL and FL sides.

## nl_indeg caveat (Section 5.4)
- `nl_indeg` is identical across every instance sharing the same nl_id (e.g. all instances of a 6-way multiplicity NL node share nl_indeg=6) -- downstream clustering may partly organize by "which NL parent" rather than purely by edge quality. Not fixed in this phase.

## Directed-only columns (Section 8 non-goal)
- `diff_text` and `depcount_signeddiff` are stored for a later direction-analysis step and must not be fed into any distance computation in this or the next phase.
