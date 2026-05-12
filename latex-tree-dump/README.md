# latex-tree-dump

This project includes three tools:

- `latex-tree-dump`: Take a single .tex file and emit a JSON representation of it.
- `latex-dump-merge`: Merge multiple JSON representations of separate documents into a single JSON.  This is intended to be used on files from the same LaTeX document - otherwise ref/label linkages will be bad.
- `latex-kg`: Post-process a single or merged JSON into a KG JSON file.  This is intended to be consumed by tools that ingest LaTeX document information into some larger KG.

This is based on the `tree-sitter-latex` parser.
This tool is different than others in that it
does not perform any interpretation on the LaTeX and instead just
focuses on parsing it and presenting that parsed document in a
structured form. This should make it relatively robust without requiring
much special setup for each document.

## Build

```
cargo build --release
```

A C compiler is the only system dependency.  Ignore the warnings emitted by
the C compiler - those are from the C code we pulled in from the third party
source and are out of our control.

The executables will be in the `target/release/` directory.

### Grammar setup

The `tree-sitter-latex` crate is broken and appears to be unmaintained.
We instead use the parser that is built from the LaTeX tree-sitter
grammar from `https://github.com/latex-lsp/tree-sitter-latex`.

The compiled grammar is provided in the grammar/ directory (with the LICENSE
file from the `tree-sitter-latex` repo).  If you want to build it directly instead
of using this version, you should install the `tree-sitter-cli` package:

```
% brew install tree-sitter-cli
```

Then within the checked out `tree-sitter-latex` directory run:

```
% tree-sitter generate --abi 14
```

The ABI version is important: it appears the newer v15 ABI is not
compatible with the Rust tree-sitter stuff, so we need to make sure we
generate a v14 ABI parser. This will produce the needed files under
the src directory:

```
parser.c
scanner.c
tree_sitter/parser.h
tree_sitter/array.h
tree_sitter/alloc.h
```

These can be copied into `grammar/src` in this project to allow it to build.

## Usage

### latex-tree-dump

```
tree-sitter tool to map a LaTeX file to a structured form

Usage: latex-tree-dump [OPTIONS]

Options:
  -i, --input <FILE>  Input LaTeX file.  STDIN if omitted
      --mode <MODE>   Output mode [default: semantic-json] [possible values: semantic, raw, sexp, semantic-json]
      --all           Include anonymous nodes (Raw mode)
      --text          Include text in leaf nodes (Raw mode)
      --ranges        Include ranges in semantic mode
  -h, --help          Print help
```

The tool has two output forms:

- **Semantic** (default) — LaTeX environments are collapsed to a
  single node with `name` and optional `title`, commands shown as a
  clean `command name="..."` with `arg`/`opt` children, sections
  labeled with their level, citations and labels surfaced as their own
  nodes. Internal destructuring of the text (e.g., parenthesis,
  commas, and so on) are ignored.
- **Raw** — This provides the full, raw tree-sitter tree with field
  labels and ranges. This is less useful for knowledge graph creation
  but can be useful if you want to access what comes out of the
  tree-sitter parser. For example, it could be useful for debugging
  the tool itself (if something unusual comes out in semantic form),
  or you may have some use for this parser-level detail.

Unknown commands and environments pass through. The tool never
generates an error for a construct it doesn't recognize; it just
renders it as `raw:<original_kind>` so nothing is silently dropped.

### latex-dump-merge

```
Merge latex-tree-dump semantic-json outputs into one document

Usage: latex-dump-merge [OPTIONS] <FILE>...

Arguments:
  <FILE>...  Input semantic-json files to merge, in the intended LaTeX processing order

Options:
      --base <FILE>    Existing merged JSON to extend (incremental mode)
  -o, --output <FILE>  Output path. STDOUT if omitted
  -h, --help           Print help
```

### latex-kg

```
Build a knowledge graph from the semantic JSON produced by latex-tree-dump

Usage: latex-kg [OPTIONS] [FILE]

Arguments:
  [FILE]  Input semantic JSON file. STDIN if omitted or '-'

Options:
      --json             Output as pretty-printed KG JSON (default)
      --d2               Output as D2 source
      --dot              Output as Graphviz dot source
      --inline-commands  Surface inline \commands (\emph, \textbf, ...) as entities
      --no-cites         Suppress 'cites' relations to external bib keys
      --full             Render every entity, not just sections + environments
      --show-follows     Include 'follows' arrows (dashed)
      --no-refs          Suppress 'refers_to' arrows
      --show-cites       Include 'cites' arrows
      --title-chars <N>  Truncate titles in node labels to N characters [default: 60]
  -h, --help             Print help

If FILE is omitted or '-', reads from stdin.

Output modes are mutually exclusive; default is --json.
Render with:
d2 --layout=elk in.d2 out.svg
dot -Tsvg in.dot -o out.svg
```


## What the semantic layer recognizes

- `\begin{x}[opt]...\end{x}` -> `environment name="x" title="opt"` with body
  as children. Same shape for math environments.
- `\section{Title}`, `\subsection{...}`, `\chapter{...}`, etc. ->
  `section level="1" title="Title"` (level is `"1"`/`"2"`/`"3"`/`"part"`/
  `"chapter"`/`"para"`/`"subpara"`).
- `\cmd[opt]{a}{b}` -> `command name="cmd"` with children `opt` / `arg` /
  `arg`. This works even when tree-sitter-latex's grammar fails to attach
  the args (which happens for unknown commands followed by `[opt]`); a
  post-pass greedily reattaches sibling `curly_group` / `brack_group` nodes
  and bracketed text fragments to the preceding command.
- `\documentclass`, `\usepackage`, `\title`, `\author` -> flat decl nodes
  with a `text` attribute.
- `\cite{a,b}` -> `citation keys="a,b"`.
- `\label{x}` / `\ref{x}` -> `label_def name="x"` / `label_ref names="x"`.
- `$...$`, `\(...\)`, `\[...\]` -> `inline_math` / `display_math` with the
  inner text as an attribute.
- `% comment` -> `comment text="..."`.
- Plain text inside paragraphs and environments is collapsed into `text`
  spans whose `content` preserves original spacing; runs of words separated
  by inline commands or citations become a `paragraph` of interleaved
  spans and inline elements.
- Anything else falls through as `raw:<kind>` with its children recursively
  converted, so it remains visible.

## Knowledge graph (`latex-kg`)

`latex-kg` consumes the JSON from `latex-tree-dump` or
`latex-dump-merge` and produces knowledge graph elements: entities
(sections, environments, math blocks, labels, refs, citations) plus
relations between them. The JSON output is the form used by tools that
wish to consume this for analysis or insertion into a tool like a
graph database. The visualization outputs are useful for debugging and
inspection purposes but little else.

### Visualization notes

D2 needs the ELK layout engine (`d2 --layout=elk paper.d2 paper.svg`) because
dagre rejects container-to-descendant arrows, which arise naturally when a
`\ref` inside an environment points at a `\label` inside that same
environment.  Note that for very large graphs, d2 will produce output that may
not be resolvable in most SVG viewers.  d2's PDF output also involves PNG rendered
elements which look terrible when zooming in to fine detail.  For any large scale
graph d2 might not be the answer - use Graphviz instead.

The Graphviz backend produces a `digraph` with `compound=true` and nested
`subgraph cluster_*` blocks for containment; cross-edges use `lhead`/`ltail`
to attach to cluster borders. Render with `dot -Tsvg paper.dot -o paper.svg`.
For very large graphs `dot` can crash on deeply nested clusters so try
`fdp` instead.

### Knowledge graph notes

Entity kinds emitted by default: `document`, `section`, `environment`
(theorem, example, equation, ...), `inline_math`, `display_math`,
`label_def`, `label_ref`, `citation`, `declaration`. Inline `\command`
nodes are *not* entities by default — pass `--inline-commands` to surface
them.

Relation kinds:

- `contains(parent, child)` - nesting within a document.
- `follows(b, a)` - `b` immediately follows sibling `a` under the same parent.
- `refers_to(ref, def)` - `\ref{x}` resolved against `\label{x}`. Unresolved
  refs go to a `dangling_refs` array.
- `cites(citation, "cite:<key>")` - external bib keys.

IDs are sequential by default (`E00001`, ...). The generator is behind
an `IdGenerator` trait so a different ID generator can be used later.
Right now if one has two separate `.tex` files for a single document,
it is necessary to do a post-processing step to renumber things to
merge the separate KG elements into a coherent whole.
