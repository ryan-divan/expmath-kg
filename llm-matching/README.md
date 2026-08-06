# LLM blueprint judge (trial)

Given one NL statement's top-10 cosine candidates, ask an LLM to decide which
(if any) formalize it - completely, partially, or not at all - instead of
relying on a fixed similarity/structural threshold like `matching/matcher.py`
or the other `matching-trials/` methods do.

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
   statement text. Writes `data/llm_blueprint_candidates.jsonl` (1,989 NL
   rows x 10 candidates = 19,890 slots; `true_fl_idx`/`cos` are kept in the
   file for later scoring only - never sent to the LLM).
2. **Not yet built:** the actual Vertex Gemini call script that reads that
   JSONL, fills `PROMPT_llm_blueprint.md`'s template per row, and writes
   verdicts back for comparison against `true_fl_idx`.

```
python fl_statement_pull.py               # Neo4j -> data/fl_statements.pkl (all 7 project DBs)
python collect_llm_blueprint_candidates.py  # -> data/llm_blueprint_candidates.jsonl
```

## Statement text: two sources, one surprising finding

`get_statement()` tries Neo4j's `FormalLanguageEntity.statement` first
(`fl_statement_pull.py` -> `data/fl_statements.pkl`), falling back to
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
  per-call template, Vertex `response_schema`)
- `data/` - `fl_statements.pkl`, `llm_blueprint_candidates.jsonl` (regenerate
  with the two scripts above; both read `matching/data/*.npz`, so re-run
  `matching/`'s own data prep first if that ever changes)
