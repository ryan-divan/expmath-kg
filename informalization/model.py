"""Public result types for the renderer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

TokenKind = Literal["word", "identifier", "symbol", "number", "string", "punctuation", "placeholder"]


@dataclass(frozen=True)
class Token:
    """One deterministic output token and its source-expression anchor."""

    kind: TokenKind
    text: str
    anchor: str
    normalized: str | None = None
    source: str | None = None

    def to_dict(self) -> dict[str, str]:
        return {key: value for key, value in asdict(self).items() if value is not None}


@dataclass(frozen=True)
class RenderResult:
    text: str
    tokens: tuple[Token, ...]

    def to_dict(self) -> dict[str, object]:
        return {"text": self.text, "tokens": [token.to_dict() for token in self.tokens]}
