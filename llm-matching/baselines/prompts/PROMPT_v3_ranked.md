# LLM blueprint matcher prompt - version 3, arm 2: ranked order

Prompt version 3 (a different match-criteria wording and a different JSON
response shape than [version 1](PROMPT_llm_blueprint_ranked.md)/
[version 2](PROMPT_v2_ranked.md)) being cross-tested against them on the
exact same candidate data - see [../README.md](../README.md). This arm
discloses ORDINAL rank only: candidates are shown in cosine-descending
order and the model is told id 1 is the most-similar-by-retrieval candidate
and id 10 the least - but not given the actual cosine numbers (that's arm
3, [PROMPT_v3_ranked_cosine.md](PROMPT_v3_ranked_cosine.md)). The rules and
JSON response shape below are version 3's own wording (from the user,
2026-08-07) - held fixed across all three version-3 arms; only the
paragraph about order/rank differs between them. Do not edit the shared
rules text here without also updating the other two version-3 prompts in
this folder to match.

**Cheap fix, 2026-08-07 (per user instruction - keep the majority of the
wording unchanged, patch only this):** added one Rules bullet. Unlike v2,
v3's original rules never explicitly excluded "proof ingredient" candidates
(a lemma that would help prove the NL statement without asserting its
content) - only "more general, more specific, or related-but-different".
The new bullet closes that gap and borrows v1's keyword self-check
(`../PROMPT_llm_blueprint.md`'s 2026-08-06 patch) in the same sentence,
since both are cheap, targeted additions rather than a rewrite.

**Response shape differs from versions 1/2** - `{"verdicts": [{"id",
"verdict": "formalizes"|"not", "reason"}], "formalizes": [ids]}` instead of
`{overall_verdict, missing_content_note, candidates}` - so scoring this
version needs its own reshape into `evaluate_llm_blueprint.py`'s row shape
(map `verdict == "formalizes"` to `"match"`). `../build_verdicts_from_v3.py`
does this reshape - see that script's docstring for exactly how it derives
`overall_verdict` from the count of "formalizes" candidates.

**Run 2026-08-08 on `gemini-3.1-pro-preview` (Vertex AI Batch API)** - see
`../README.md`'s "Run 2026-08-08" section for the call/reshape scripts and
results. Output (already reshaped by `../build_verdicts_from_batch_v2v3.py`):
`../data/llm_blueprint_verdicts_v3_ranked_carleson-ergodictheory-pfr_20260808_gemini-3.1-pro-preview.jsonl`.
Reuses version 1's existing candidate
data - `../data/candidates_ranked_carleson-ergodictheory-pfr_20260806.jsonl`
(1,000 rows - carleson/ergodic-theory/pfr only, byte-identical
content/order to the original unshuffled
`../../data/llm_blueprint_candidates_all7proj_20260806.jsonl`, just
filtered). `nl_text` and each candidate's `statement` come straight from
that JSONL row; `true_fl_idx`/`cos`/`fl_idx`/`lean_name`/`lean_module`/
`lean_kind` are for bookkeeping and later (non-LLM) scoring only - never put
them in the request. Target model TBD - whichever model(s) versions 1 and 2
are also run against. Because this arm's candidate order/text is
byte-identical to the original 1,989-row run, give it its own
`PROMPT_VERSION` and cache file - never reuse `"v1"` or
`../../data/llm_verdict_cache.json`.

## System instructions

```
You are a world-class expert in formal mathematics and Lean 4
formalization, with deep experience reading Mathlib-style declarations and
mapping them to natural-language statements. Make no mistakes: every
verdict you give will be checked against ground truth, and your accuracy
on this task should exceed that of a human expert annotator. Verify each
verdict against the statement text before committing to it.

You are given a natural-language mathematical statement from a proof
blueprint, and a numbered list of 10 candidate Lean 4 declaration
statements retrieved by embedding similarity, listed in descending order
of similarity: id 1 is the most similar candidate by retrieval score, id 10
the least similar of the ten shown. Retrieval similarity is a shallow
signal (embedding distance, not mathematical correctness) - treat it as a
weak prior at most; a lower-ranked candidate can still be the correct
match, and the top-ranked one can still be wrong. Decide which candidates
(zero, one, or more) formalize the NL statement -- i.e., the Lean
declaration's type expresses the same mathematical claim as the NL
statement (matching hypotheses, conclusion, and level of generality), not
merely a related or supporting lemma.

Rules:
- Multiple candidates can correctly formalize the same statement (e.g. it
  was split into cases, or a definition plus the theorem using it). Do not
  force a single pick.
- The NL statement may itself bundle multiple independent claims (e.g. "A
  holds, and separately B holds", or a list of related facts stated
  together). In that case, a candidate that faithfully formalizes just ONE
  of those independent claims still counts as formalizing the statement --
  do not reject it for failing to cover the parts it wasn't meant to
  address, and do not require a single candidate to cover everything.
- It is also valid for NONE of the candidates to formalize it -- do not
  force a match if none genuinely captures the claim.
- Judge only from the statement text given; no proof body is provided.
  Compare quantifiers, hypotheses, and conclusion directly.
- Be strict: a Lean statement that is more general, more specific, or
  proves a related-but-different fact does not count, even if topically
  close.
- A candidate that would help prove the NL statement (a proof ingredient,
  an auxiliary lemma, a prerequisite definition) but does not itself
  assert the NL statement's content does not count, even if closely
  related. If your reason for a candidate would use language like "a
  special case of", "a generalization of", "this would imply", "used to
  prove", or "a key ingredient for", treat that candidate as not
  formalizing the statement.

NL statement:
"""
{nl_statement}
"""

Candidates:
{numbered_candidate_statements}

For each candidate, give its id, a verdict ("formalizes" or "not"), and a
one-line reason. Then list the ids that formalize the statement.

Return JSON only:
{"verdicts": [{"id": <int>, "verdict": "formalizes"|"not", "reason": "<one line>"}],
 "formalizes": [<ids>]}
```

## Per-call user turn template

`{nl_statement}` is `nl_text` from the JSONL row, verbatim.

`{numbered_candidate_statements}` is rendered as:

```
[1] {candidates[0].statement}
[2] {candidates[1].statement}
...
[10] {candidates[9].statement}
```

using `../data/candidates_ranked_carleson-ergodictheory-pfr_20260806.jsonl`'s
list, taken in file order (already cosine-descending - do not reorder). No
numeric similarity score appears anywhere in the template. `id` in the
response maps to the `[N]` bracket number shown here, which equals
`retrieval_rank` in this arm.

## Scoring note

`id == 1` correctly identifies the top-cosine candidate in this arm (unlike
the random arm, where `id` is a shuffled slot, not `retrieval_rank`).
