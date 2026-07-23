# Structural Lean expression informalizer

This self-contained Python package renders lean-kg `type_syntax` JSON directly
as a natural-language/TeX scaffold. Its primary result is a
deterministic sequence of typed tokens. Each token has a JSONPath-like anchor
back to its originating expression node; `text` is only a convenient
human-readable view of the same sequence.

The renderer intentionally has no Mathlib vocabulary. A small closed table
covers logic, relations, arithmetic, membership/subset, and elaborated
numerals. Every other constant is preserved as an identifier and receives a
generic `normalized` form derived from namespaces, underscores, and CamelCase.
Instance-implicit binders and their direct bound-variable arguments are omitted
as elaboration plumbing, while all other expression structure remains visible.

Unicode Greek, variant Greek, sub/superscripts, primes, and Unicode mathematical
alphabets are converted by general Unicode rules. Thus `γ₁`, `φ`, and `𝕜`
become `\gamma_{1}`, `\varphi`, and `\mathbb{k}`. Ordinary named constants are
preserved verbatim rather than translated through a corpus-specific vocabulary.
TeX delimiters (`$` or `\(...\)`) are deliberately not inserted, so callers can
tokenize or embed the math fragments directly.

```sh
python3 -m informalization math-kg-tools/lean-kg/v4.29.0-rc6/tester.json
python3 -m informalization input.json --json
```

Public API:

```python
from informalization import render_syntax
result = render_syntax(type_syntax, declaration_kind="theorem")
print(result.text)
print([token.to_dict() for token in result.tokens])
```

The CLI and primary API use `type_syntax`. This representation already has
flat applications, semantic operators, local names, and arrow/binder
classification, avoiding the cost of traversing the fully elaborated kernel
term. `render_expr` remains available only as a compatibility fallback for old
records that lack `type_syntax`.
