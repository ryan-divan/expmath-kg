"""
Regex-based sentence splitter for LaTeX prose.

This uses a protect/split/restore strategy:
1. Clean common LaTeX wrappers into readable text.
2. Hide TeX/math spans that contain punctuation but should not create sentence cuts.
3. Split on likely sentence boundaries.
4. Restore the exact hidden spans.

Usage:
    python sentence_parser/regex_splitter.py tex/ch2.tex
    python sentence_parser/regex_splitter.py tex/ch2.tex --json
    python sentence_parser/regex_splitter.py tex/ch2.tex --raw-tex
"""

from __future__ import annotations
import argparse
import json
import re
from pathlib import Path


PLACEHOLDER = "___TEXSPAN_{:06d}___"
SPLIT_MARK = "\n___SENTENCE_SPLIT___\n"

PROTECT_PATTERNS = [
    re.compile(r"\[footnote:[^\]]*\]"),
    # Display math first, before inline math.
    re.compile(r"\$\$[\s\S]*?\$\$"),
    re.compile(r"\\\[[\s\S]*?\\\]"),
    # Inline math.
    re.compile(r"(?<!\\)\$(?:\\.|[^$\\])*(?<!\\)\$"),
    # Common LaTeX commands with one level of nested braces.
    re.compile(
        r"""\\[A-Za-z@]+\*?"""
        r"""(?:\s*\[[^\[\]]*\])?"""
        r"""(?:\s*\{(?:[^{}]|\{[^{}]*\})*\})+"""
    ),
    # Decimal numbers.
    re.compile(r"\b\d+\.\d+\b"),
    # Abbreviations common in ch2.tex. Protect only mid-sentence etc.
    re.compile(r"\b(?:e\.g|i\.e|cf)\."),
    re.compile(r"\betc\.(?=\s+[a-z])"),
]

SENTENCE_BOUNDARY = re.compile(
    r"""([.!?][`'")\]\}»”’]*)"""
    r"""\s+"""
    r"""(?=(?:___TEXSPAN_\d{6}___|\\(?:begin|end|section|chapter)\b|[A-Z0-9$(`]))"""
)

MATH_PROTECT_PATTERNS = [
    re.compile(r"\$\$[\s\S]*?\$\$"),
    re.compile(r"\\\[[\s\S]*?\\\]"),
    re.compile(r"(?<!\\)\$(?:\\.|[^$\\])*(?<!\\)\$"),
]

DROP_COMMANDS = {"index", "label", "pageref"}

UNWRAP_COMMANDS = {
    "emph",
    "textup",
    "textbf",
    "textit",
    "textrm",
    "textsc",
    "texttt",
    "mathbf",
    "mathrm",
}

REFERENCE_COMMANDS = {
    "ref",
    "eqref",
    "autoref",
    "cref",
    "Cref",
    "cite",
    "citet",
    "citep",
}


def normalize_soft_newlines(text: str) -> str:
    """Join TeX source lines that are wrapped inside the same paragraph."""
    return re.sub(r"(?<!\n)\n(?!\n)", " ", text)


def strip_comments(text: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", text)


def protect_with_patterns(text: str, patterns: list[re.Pattern[str]]) -> tuple[str, list[str]]:
    spans: list[str] = []

    def hide(match: re.Match[str]) -> str:
        spans.append(match.group(0))
        return PLACEHOLDER.format(len(spans) - 1)

    for pattern in patterns:
        text = pattern.sub(hide, text)
    return text, spans


def protect(text: str) -> tuple[str, list[str]]:
    return protect_with_patterns(text, PROTECT_PATTERNS)


def restore(text: str, spans: list[str]) -> str:
    def show(match: re.Match[str]) -> str:
        return spans[int(match.group(1))]

    previous = None
    while previous != text:
        previous = text
        text = re.sub(r"___TEXSPAN_(\d{6})___", show, text)
    return text


def command_arg(text: str, start: int) -> tuple[str, int] | None:
    if start >= len(text) or text[start] != "{":
        return None

    depth = 0
    index = start
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : index], index + 1
        index += 1
    return None


def skip_optional_arg(text: str, index: int) -> int:
    while index < len(text) and text[index].isspace():
        index += 1
    if index >= len(text) or text[index] != "[":
        return index

    depth = 0
    cursor = index
    while cursor < len(text):
        char = text[cursor]
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                return cursor + 1
        cursor += 1
    return index


def replace_latex_commands(text: str) -> str:
    out = []
    index = 0

    while index < len(text):
        if text[index] != "\\":
            out.append(text[index])
            index += 1
            continue

        match = re.match(r"\\([A-Za-z@]+)\*?", text[index:])
        if not match:
            out.append(text[index])
            index += 1
            continue

        command = match.group(1)
        command_end = index + len(match.group(0))
        cursor = skip_optional_arg(text, command_end)
        parsed = command_arg(text, cursor)

        if command in DROP_COMMANDS:
            index = parsed[1] if parsed else cursor
        elif command == "footnote":
            if parsed:
                out.append(f" [footnote: {parsed[0]}] ")
                index = parsed[1]
            else:
                index = cursor
        elif command in UNWRAP_COMMANDS | REFERENCE_COMMANDS:
            if parsed:
                out.append(parsed[0])
                index = parsed[1]
            else:
                index = cursor
        else:
            out.append(match.group(0))
            index = command_end

    return "".join(out)


def clean_latex(tex: str) -> str:
    tex = strip_comments(tex)
    tex, math_spans = protect_with_patterns(tex, MATH_PROTECT_PATTERNS)

    tex = re.sub(
        r"\\(?:chapter|section|subsection|subsubsection)\*?(?:\[[^\]]*\])?\{([^{}]*)\}",
        r"\1.",
        tex,
    )
    tex = re.sub(
        r"\\begin\{[A-Za-z*-]+\}(?:\[([^\]]+)\])?",
        lambda match: f"{match.group(1)}. " if match.group(1) else " ",
        tex,
    )
    tex = re.sub(r"\\end\{[A-Za-z*-]+\}", " ", tex)
    tex = re.sub(r"\{\\bf\s+([^{}]+)\}", r"\1", tex)
    tex = re.sub(r"\\break\b", " ", tex)
    previous = None
    while previous != tex:
        previous = tex
        tex = replace_latex_commands(tex)
    tex = tex.replace("``", '"').replace("''", '"')
    tex = tex.replace(r"\,", " ")
    tex = tex.replace(r"\;", " ")
    tex = tex.replace(r"\:", " ")
    tex = re.sub(r"[ \t]+", " ", tex)

    return restore(tex, math_spans)


def split_sentences(tex: str, clean: bool = True) -> list[str]:
    if clean:
        tex = clean_latex(tex)
    normalized = normalize_soft_newlines(tex)
    protected, spans = protect(normalized)
    marked = SENTENCE_BOUNDARY.sub(r"\1" + SPLIT_MARK, protected)
    sentences = []

    for chunk in marked.split(SPLIT_MARK):
        sentence = restore(chunk.strip(), spans)
        if sentence:
            sentences.append(sentence)

    return sentences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tex_file", type=Path)
    parser.add_argument("--json", action="store_true", help="Write sentences as a JSON array.")
    parser.add_argument(
        "--raw-tex",
        action="store_true",
        help="Split original TeX without stripping LaTeX wrappers.",
    )
    parser.add_argument(
        "--delimiter",
        default="\n-----\n",
        help="Delimiter used for plain text output.",
    )
    args = parser.parse_args()

    sentences = split_sentences(args.tex_file.read_text(encoding="utf-8"), clean=not args.raw_tex)
    if args.json:
        print(json.dumps(sentences, indent=2, ensure_ascii=False))
    else:
        print(args.delimiter.join(sentences))


if __name__ == "__main__":
    main()
