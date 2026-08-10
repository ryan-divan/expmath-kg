# LLM blueprint judge

Given one NL statement's top-10 cosine candidates, ask an LLM to decide which
(if any) formalize it - completely, partially, or not at all - instead of
relying on a fixed similarity/structural threshold like `matching/matcher.py`
or the other `matching-trials/` methods do. Two sibling folders, in
chronological order:

- [old-judge-run/](old-judge-run/) - the original attempt: one fixed
  prompt, candidates sent in (undisclosed) cosine-descending order, scored on
  all 7 projects with `gemini-2.5-pro`. Superseded, but its
  `collect_llm_blueprint_candidates.py` (candidate retrieval) and
  `evaluate_llm_blueprint.py` (scoring functions) are still live dependencies
  of `baselines/`.
- [baselines/](baselines/) - the current pipeline: does
  disclosing retrieval order and/or cosine score to the matcher LLM change its
  verdicts? Three ordering arms x three prompt-wording versions, scored on
  `gemini-3.1-pro-preview` and `claude-opus-5`. See that folder's README for
  the full pipeline, results, and data layout.
