# LLM blueprint judge (trial)

Given one NL statement's top-10 cosine candidates, ask an LLM to decide which
(if any) formalize it - completely, partially, or not at all - instead of
relying on a fixed similarity/structural threshold like `matching/matcher.py`
or the other `matching-trials/` methods do.

**Superseded by [../baselines/](../baselines/) - see that folder for
the current pipeline.** This folder's own stage-1/stage-2 gemini-2.5-pro judge
run (the scripts that produced `data/llm_blueprint_verdicts_all7proj_20260806_gemini-2.5-pro.jsonl`
and `data/llm_blueprint_verified_all7proj_20260806_gemini-2.5-pro.jsonl`) used a prompt that predates the
2026-08-06 specialization/generalization/proof-ingredient exclusion patch
below (the fix for a 0.50 slot-precision issue) and was never rerun against
it - the call/verify scripts (`call_llm_blueprint_judge.py`,
`call_llm_judge_verify.py`, `PROMPT_llm_judge_verify.md`) were removed
2026-08-07 as superseded once `baselines/` validated the patched
prompt on `claude-opus-5`. Their output data stays in `data/` for the record.
`collect_llm_blueprint_candidates.py` and `evaluate_llm_blueprint.py` remain -
both are still live dependencies of `baselines/`.

## Data source

Reads the per-project cosine-similarity blocks straight from the main
`matching/data/<project>.npz` files (`cos`, `truth`, `lean_name`/
`lean_module`/`lean_kind`, `nl_text`/`nl_title`/`nl_kind`) - **not** a
separate snapshot. This trial is a different judging method on the same
candidates `matcher.py` uses, not a different data universe (unlike
`matching-trials/hungarian`, which does use its own snapshot - see that
folder's README).

## Pipeline

1. `collect_llm_blueprint_candidates.py` - the non-LLM half. Plain top-10
   `cos` ranking (deliberately simpler than `matcher.py`'s RRF/softmax
   selection) per NL statement, enriched with each candidate's real Lean
   statement text. Writes `data/llm_blueprint_candidates_all7proj_20260806.jsonl` (1,989 NL
   rows x 10 candidates = 19,890 slots; `true_fl_idx`/`cos` are kept in the
   file for later scoring only - never sent to the LLM).
2. The actual judge call, plus the baselines and model comparison
   built on top of it, now live entirely in
   [../baselines/](../baselines/) - see that folder's README for the
   current pipeline (candidates above -> per-arm datasets -> `claude-opus-5`
   -> scoring). `evaluate_llm_blueprint.py` here supplies the shared
   scoring/statistics functions `baselines/`'s evaluators import.

```
python fl_statement_pull.py               # Neo4j -> data/fl_statements_all7proj_20260806.pkl (all 7 project DBs)
python collect_llm_blueprint_candidates.py  # -> data/llm_blueprint_candidates_all7proj_20260806.jsonl
```

## Statement text: two sources, one surprising finding

`get_statement()` tries Neo4j's `FormalLanguageEntity.statement` first
(`fl_statement_pull.py` -> `data/fl_statements_all7proj_20260806.pkl`), falling back to
`lean_source.py`'s local-`.lean`-file regex scan only if Neo4j's is null.

**gda's own documented Neo4j gap turned out to be stale.**
`gda/analysis/lean_source.py`'s docstring claims
`FormalLanguageEntity.content`/`.statement` come back NULL (checked there for
carleson/pfr) and works around it by regex-scanning local `.lean` files
instead. Live-querying all 7 of this trial's Neo4j databases directly
(2026-08-05) found both properties populated at 93-100% in every one,
including `flt` (99.7%) and `localic-caratheodory` (99.1%) - the two projects
with no local checkout under `projects/` at all. These databases were
evidently re-ingested with a fixed extractor since gda's finding was written -
don't trust that docstring's NULL claim without re-checking live. Better
still, `.statement` is already signature-only (elaborator-derived, not
text-truncated): on a case a hand-rolled regex truncator got wrong
(`RelMfld`, sphere-eversion - the regex produced a near-useless
`'def RelMfld'`), Neo4j's `.statement` correctly kept the doc-comment,
`@[reducible]` attribute, and the defining RHS, since this `def` has no
explicit return type to stop at.

In the actual run, all 19,890 candidate slots resolved via Neo4j - the local
regex fallback (`lean_source.py`, validated separately at 99.8% clean cut
points / 69% average character reduction across 14,903 real declarations, see
`truncate_to_signature()`) currently sees zero use, but stays in place for
future reruns or projects where Neo4j coverage might be thinner.

## Files

- `fl_statement_pull.py` - Neo4j pull, `(module, name) -> {statement, content}`, all 7 DBs
- `lean_source.py` - local `.lean`-file regex fallback + signature truncation
- `collect_llm_blueprint_candidates.py` - top-10 retrieval + statement enrichment
- `PROMPT_llm_blueprint.md` - the approved LLM prompt (system instructions,
  per-call template, Vertex `response_schema`) - patched 2026-08-06 with the
  exclusion criteria `baselines/`'s prompts also use
- `evaluate_llm_blueprint.py` - scoring/statistics functions, imported by
  `baselines/`'s evaluators; not run standalone anymore (see below)
- `data/` - `fl_statements_all7proj_20260806.pkl`,
  `llm_blueprint_candidates_all7proj_20260806.jsonl` (regenerate with the two
  scripts above; both read `matching/data/*.npz`, so re-run `matching/`'s own
  data prep first if that ever changes), plus
  `llm_blueprint_verdicts_all7proj_20260806_gemini-2.5-pro.jsonl` /
  `llm_blueprint_verified_all7proj_20260806_gemini-2.5-pro.jsonl` /
  `llm_verdict_cache.json` / `llm_verify_cache.json` /
  `evaluation_summary_all7proj_20260806_gemini-2.5-pro.json` /
  `evaluation_summary_excl-localic-caratheodory_20260806_gemini-2.5-pro.json` -
  kept for the record from the retired gemini-2.5-pro stage-1/stage-2 run
  (see superseded note above); nothing regenerates these anymore. Filenames
  are labeled `_{projects}_{date}_{model}` throughout `data/` (here and in
  `baselines/data/`) so runs across models/dates don't collide or
  get confused for one another.
