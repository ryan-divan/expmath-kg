"""Read a Lean declaration's actual source text (doc-comment through the end
of its body) straight off the checked-out project's .lean files, keyed by
(module, name) - matching/data/<project>.npz's own lean_module/lean_name
columns, no fl_id/Neo4j needed.

Standalone reimplementation of the same technique as gda/analysis/lean_source.py
(regex-based declaration-boundary scan, not a real Lean parser) - written fresh
here rather than imported, per this project's existing no-gda-reuse boundary.
Neo4j's FormalLanguageEntity.content/.statement properties are NOT a usable
alternative: gda's own investigation found them NULL across every declaration
checked (confirmed for carleson/pfr) - this is the only working source of real
Lean statement text in this whole pipeline right now.

Returns the FULL declaration block (doc-comment + signature + proof/body), not
just the signature - deliberately not attempting to truncate proofs off
theorems, since a robust general truncation would need real Lean parsing
(nested `:=` inside a signature's own let/default-args make naive
string-splitting unreliable) and this full-block technique is the one already
validated against this corpus. If LLM token cost from including full proofs
becomes a real problem, revisit with measurement in hand rather than
truncating blind.

    python lean_source.py            # smoke-test: print a couple real extractions
"""
from __future__ import annotations

import re
from pathlib import Path

PROJECTS_ROOT = Path(__file__).resolve().parents[3] / "projects"

# matching/data/<project>.npz's project name -> checkout folder under
# PROJECTS_ROOT. flt / localic-caratheodory have no local checkout as of
# 2026-08-05 (checked via `ls ../projects`) - fl_statement() returns None for
# every declaration in those two until/unless they're cloned.
PROJECT_DIR = {
    "brownian-motion": "brownian-motion",
    "carleson": "carleson",
    "ergodic-theory": "lean4-ergodic-theory",
    "pfr": "pfr",
    "sphere-eversion": "sphere-eversion",
}

_DECL_BOUNDARY_RE = re.compile(
    r"^(?:"
    r"/-"
    r"|(?:@\[.*\]\s*)?(?:private\s+|protected\s+|noncomputable\s+)*"
    r"(?:theorem|lemma|def|abbrev|instance|structure|class|inductive|example)\b"
    r"|#(?:check|eval|print)\b"
    r"|namespace\b|end\b|section\b"
    r")"
)
_DECL_LINE_RE = re.compile(
    r"^(?:@\[.*\]\s*)?(?:private\s+|protected\s+|noncomputable\s+)*"
    r"(?:theorem|lemma|def|abbrev|instance|structure|class|inductive|example)\s+"
    r"(_root_\.)?([^\s(){}\[\]:]+)"
)
_NAMESPACE_RE = re.compile(r"^namespace\s+(\S+)")
_SECTION_RE = re.compile(r"^section(?:\s+(\S+))?\s*$")
_END_RE = re.compile(r"^end(?:\s+\S+)?\s*$")

_lines_cache: dict[Path, list[str]] = {}
_boundaries_cache: dict[Path, list[int]] = {}
_index_cache: dict[Path, dict[str, int]] = {}


def _module_to_path(project: str, module: str) -> Path | None:
    folder = PROJECT_DIR.get(project)
    if folder is None:
        return None
    rel = module.lstrip("\\").replace(".", "/") + ".lean"
    return PROJECTS_ROOT / folder / rel


def _lines(path: Path) -> list[str]:
    if path not in _lines_cache:
        _lines_cache[path] = path.read_text(encoding="utf-8").splitlines()
    return _lines_cache[path]


def _boundaries(path: Path) -> list[int]:
    if path not in _boundaries_cache:
        lines = _lines(path)
        idxs = [i for i, l in enumerate(lines) if _DECL_BOUNDARY_RE.match(l)]
        idxs.append(len(lines))
        _boundaries_cache[path] = idxs
    return _boundaries_cache[path]


def _decl_index(path: Path) -> dict[str, int]:
    """Fully-qualified declaration name -> line index, honoring namespace/section
    (never nested in this corpus - a flat stack is enough)."""
    if path not in _index_cache:
        stack = []
        index = {}
        for i, l in enumerate(_lines(path)):
            m_ns = _NAMESPACE_RE.match(l)
            if m_ns:
                stack.append(("namespace", m_ns.group(1)))
                continue
            m_sec = _SECTION_RE.match(l)
            if m_sec:
                stack.append(("section", m_sec.group(1)))
                continue
            if _END_RE.match(l):
                if stack:
                    stack.pop()
                continue
            m_decl = _DECL_LINE_RE.match(l)
            if m_decl:
                is_root, written = m_decl.groups()
                namespaces = [name for kind, name in stack if kind == "namespace"]
                qualified = written if (is_root or not namespaces) else ".".join(namespaces) + "." + written
                index.setdefault(qualified, i)
        _index_cache[path] = index
    return _index_cache[path]


def fl_statement(project: str, module: str, name: str) -> str | None:
    """The declaration's real Lean source (doc-comment through end of body), or
    None if this project has no local checkout, the module has no matching .lean
    file, or `name` can't be found in it (e.g. compiler-generated declarations
    like `.sizeOf_spec` have no literal source)."""
    path = _module_to_path(project, module)
    if path is None or not path.exists():
        return None
    decl_line = _decl_index(path).get(name)
    if decl_line is None:
        return None
    lines = _lines(path)
    start = decl_line
    j = decl_line - 1
    while j >= 0 and lines[j].strip() == "":
        j -= 1
    if j >= 0 and lines[j].rstrip().endswith("-/"):
        k = j
        while k >= 0 and not lines[k].lstrip().startswith("/--"):
            k -= 1
        if k >= 0:
            start = k
    end = next(b for b in _boundaries(path) if b > decl_line)
    block = lines[start:end]
    while block and block[-1].strip() == "":
        block.pop()
    return "\n".join(block)


_OPEN = "([{⟨"
_CLOSE = ")]}⟩"
_WHERE_RE = re.compile(r"where\b")


def _find_signature_end(text: str) -> int | None:
    """Index in `text` where the declaration's type/signature ends - right
    before the body-introducing `:=` or `where` - scanning at bracket-depth 0
    only and skipping over string literals and line/block comments, so a
    `:=` or bracket inside a default-argument value, a doc-comment, or a
    string can't be mistaken for the real cut point. Returns None if no such
    point is found (caller should keep the full block rather than guess)."""
    depth = 0
    i, n = 0, len(text)
    while i < n:
        two = text[i:i + 2]
        if two == "--":
            j = text.find("\n", i)
            i = n if j == -1 else j
            continue
        if two == "/-":
            block_depth, j = 1, i + 2
            while j < n and block_depth > 0:
                if text[j:j + 2] == "/-":
                    block_depth += 1
                    j += 2
                elif text[j:j + 2] == "-/":
                    block_depth -= 1
                    j += 2
                else:
                    j += 1
            i = j
            continue
        c = text[i]
        if c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        if depth == 0 and two == ":=":
            return i
        if depth == 0:
            m = _WHERE_RE.match(text, i)
            if m and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
                return i
        if c in _OPEN:
            depth += 1
        elif c in _CLOSE:
            depth = max(0, depth - 1)
        i += 1
    return None


def truncate_to_signature(block: str) -> str:
    """Cut a full declaration block (as returned by fl_statement) down to just
    the doc-comment + signature/type, dropping the `:=`/`where` body - the
    proof itself is irrelevant to "does this formalize the NL statement" and
    can dwarf the signature token-wise (real corpus example: a full theorem
    block ran ~4,700 chars, almost all of it tactic proof). Falls back to the
    unmodified block if no depth-0 cut point is found, rather than guessing
    wrong - e.g. compiler-generated or unusually-formatted declarations."""
    end = _find_signature_end(block)
    if end is None:
        return block
    return block[:end].rstrip()


def fl_statement_signature(project: str, module: str, name: str) -> str | None:
    """fl_statement(), truncated to just the doc-comment + signature (see
    truncate_to_signature) - the form meant for LLM input."""
    block = fl_statement(project, module, name)
    return None if block is None else truncate_to_signature(block)


if __name__ == "__main__":
    tests = [
        ("brownian-motion", "BrownianMotion.Gaussian.Gaussian",
         "ProbabilityTheory.HasGaussianLaw.charFun_map_real"),
        ("carleson", "Carleson.Antichain.AntichainOperator", "dach_bound"),
    ]
    for project, module, name in tests:
        text = fl_statement(project, module, name)
        print(f"=== {project} :: {module} :: {name} ===")
        print(text if text is not None else "(not found)")
        print()
