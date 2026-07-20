//! A small semantic layer over the tree-sitter-latex CST.
//!
//! This is a one-pass best-effort transformation: for the high-frequency
//! constructs (environments, commands, sections, citations, labels, includes,
//! comments, math, text) we produce clean nodes with the meaningful pieces
//! pulled out of fields. Anything we don't explicitly recognize falls through
//! to a `raw` wrapper that preserves the original kind and recursively
//! converts its children, so unknown constructs still surface — they just
//! don't get any fancy treatment.

use serde::{Deserialize, Serialize};
use std::fmt::Write;
use tree_sitter::Node;

/// Provenance metadata attached to the root document node when produced by
/// `latex-tree-dump` in semantic modes.
#[derive(Debug, Serialize, Deserialize)]
pub struct ToolInfo {
    pub name: String,
    pub version: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Provenance {
    pub input: String,
    pub filename: String,
    pub hash: String,
    pub hash_algo: String,
    pub read_at: String,
    pub tool: ToolInfo,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ns: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inputs: Option<Vec<Provenance>>,
}

/// A node in the semantic tree.
#[derive(Debug, Serialize, Deserialize)]
pub struct SemNode {
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Provenance>,
    /// Ordered key-value attributes (name, title, key, etc.).
    pub attrs: Vec<(String, String)>,
    pub start: (usize, usize),
    pub end: (usize, usize),
    pub children: Vec<SemNode>,
    /// If we are trying to compute the numbers for elements like sections, chapters, figures, etc.,
    /// we store them here.  This is useful if the author hardcoded numbers in the text and we need
    /// to reconstruct what document elements they likely referred to.
    pub computed_number: Option<String>,
}

impl SemNode {
    fn new(kind: &str, node: Node) -> Self {
        let s = node.start_position();
        let e = node.end_position();
        Self {
            kind: kind.to_string(),
            provenance: None,
            attrs: Vec::new(),
            start: (s.row, s.column),
            end: (e.row, e.column),
            children: Vec::new(),
            computed_number: None,
        }
    }

    fn synthetic(kind: &str, start: (usize, usize), end: (usize, usize)) -> Self {
        Self {
            kind: kind.to_string(),
            provenance: None,
            attrs: Vec::new(),
            start,
            end,
            children: Vec::new(),
            computed_number: None,
        }
    }

    fn attr(mut self, k: &str, v: impl Into<String>) -> Self {
        self.attrs.push((k.to_string(), v.into()));
        self
    }

    fn with_children(mut self, c: Vec<SemNode>) -> Self {
        self.children = c;
        self
    }

    /// Ergonomic lookup function since our attributes are just a list not a map.
    pub fn lookup_attribute(&self, attr: &str) -> Option<String> {
        for (aname, aval) in &self.attrs {
            if aname.as_str() == attr {
                return Some(aval.clone());
            }
        }
        None
    }
}

// ---------- helpers ------------------------------------------------------

fn raw_text(node: Node, source: &[u8]) -> String {
    let bytes = &source[node.start_byte()..node.end_byte()];
    String::from_utf8_lossy(bytes).into_owned()
}

fn line_starts(source: &[u8]) -> Vec<usize> {
    let mut out = vec![0];
    for (i, &b) in source.iter().enumerate() {
        if b == b'\n' {
            out.push(i + 1);
        }
    }
    out
}

fn point_at(line_starts: &[usize], byte: usize) -> (usize, usize) {
    // `line_starts` is sorted; find last line start <= byte.
    let row = match line_starts.binary_search(&byte) {
        Ok(i) => i,
        Err(i) => i.saturating_sub(1),
    };
    (row, byte.saturating_sub(line_starts[row]))
}

fn inner_bounds(node: Node, source: &[u8]) -> (usize, usize) {
    let mut s = node.start_byte();
    let mut e = node.end_byte();
    if s < e {
        match source[s] {
            b'{' | b'[' => s += 1,
            _ => {}
        }
    }
    if s < e {
        match source[e - 1] {
            b'}' | b']' => e -= 1,
            _ => {}
        }
    }
    (s, e)
}

/// Strip a single matching pair of `{}` or `[]` from the outside of a group's
/// raw text. Whitespace inside is preserved.
fn strip_outer_delims(s: &str) -> String {
    let t = s.trim();
    let mut chars = t.chars();
    let first = chars.next();
    let last = chars.next_back();
    match (first, last) {
        (Some('{'), Some('}')) | (Some('['), Some(']')) => chars.as_str().to_string(),
        _ => t.to_string(),
    }
}

fn field_inner(node: Node, field: &str, source: &[u8]) -> Option<String> {
    let f = node.child_by_field_name(field)?;
    Some(strip_outer_delims(&raw_text(f, source)))
}

fn convert_flow_children(node: Node, source: &[u8], line_starts: &[usize]) -> Vec<SemNode> {
    let raw = collect_named(node);
    convert_block_children(
        &raw,
        source,
        line_starts,
        Some((node.start_byte(), node.end_byte())),
    )
}

/// Whether a `text` node has only leaf-kind children (word/operator/letter/
/// punctuation/sub-/superscript). When true, the parent's source slice can
/// be used verbatim for the merged content; when false, the text node
/// contains inline entities (label_reference, citation, generic_command, ...)
/// that must be surfaced individually.
fn text_has_only_leaves(node: Node) -> bool {
    const LEAF_KINDS: &[&str] = &[
        "word",
        "operator",
        "letter",
        "punctuation",
        "superscript",
        "subscript",
    ];
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if !LEAF_KINDS.contains(&child.kind()) {
            return false;
        }
    }
    true
}

fn collect_named(parent: Node) -> Vec<Node> {
    let mut out = Vec::new();
    let mut cursor = parent.walk();
    for child in parent.named_children(&mut cursor) {
        out.push(child);
    }
    out
}

/// Convert a sibling list with command-argument merging. Tree-sitter-latex
/// sometimes leaves `curly_group` / `brack_group` nodes as siblings of an
/// unrecognized command rather than as attached args (typically when an
/// optional `[...]` interrupts arg detection). This pass greedily glues
/// trailing sibling groups onto the preceding command — both when the command
/// is a direct sibling and when it's the last inline element of a converted
/// `paragraph`.
fn convert_block_children(
    raw: &[Node],
    source: &[u8],
    line_starts: &[usize],
    bounds: Option<(usize, usize)>,
) -> Vec<SemNode> {
    // Default path: preserve existing behavior (named-only, no interstitial
    // punctuation recovery).
    if bounds.is_none() {
        let mut out: Vec<SemNode> = Vec::new();
        let mut i = 0;
        while i < raw.len() {
            let n = raw[i];
            if n.kind() == "generic_command" {
                let mut sn = convert_command(n, source, line_starts);
                i += 1;
                consume_trailing_arg_groups(&mut sn, raw, &mut i, source, line_starts);
                out.push(sn);
                continue;
            }

            let sn = convert(n, source, line_starts);
            i += 1;

            // If the converted node is a paragraph whose last child is a command,
            // try to attach following sibling groups to that nested command.
            let mut sn = sn;
            let trailing_command = matches!(sn.kind.as_str(), "paragraph")
                && sn
                    .children
                    .last()
                    .map(|c| c.kind == "command")
                    .unwrap_or(false);
            if trailing_command {
                let mut cmd = sn.children.pop().unwrap();
                consume_trailing_arg_groups(&mut cmd, raw, &mut i, source, line_starts);
                sn.children.push(cmd);
            }
            out.push(sn);
        }
        return out;
    }

    #[derive(Debug)]
    struct TextAcc {
        end_byte: usize,
        start: (usize, usize),
        end: (usize, usize),
        content: String,
    }

    fn flush_text(out: &mut Vec<SemNode>, acc: &mut Option<TextAcc>) {
        if let Some(t) = acc.take() {
            out.push(SemNode::synthetic("text", t.start, t.end).attr("content", t.content));
        }
    }

    fn push_text_piece(
        out: &mut Vec<SemNode>,
        acc: &mut Option<TextAcc>,
        start_byte: usize,
        end_byte: usize,
        start: (usize, usize),
        end: (usize, usize),
        content: String,
    ) {
        if content.is_empty() {
            return;
        }
        match acc {
            Some(t) if t.end_byte == start_byte => {
                t.end_byte = end_byte;
                t.end = end;
                t.content.push_str(&content);
            }
            _ => {
                flush_text(out, acc);
                *acc = Some(TextAcc {
                    end_byte,
                    start,
                    end,
                    content,
                });
            }
        }
    }

    fn gap_is_mergeable_for_text(gap: &[u8]) -> bool {
        gap.iter()
            .all(|&b| b.is_ascii_whitespace() || b.is_ascii_punctuation())
    }

    let (container_start, container_end) = bounds.unwrap();

    let mut out: Vec<SemNode> = Vec::new();
    let mut pending_text: Option<TextAcc> = None;
    let mut prev_end = container_start;

    let mut i = 0;
    while i < raw.len() {
        let n = raw[i];

        // Preserve anonymous tokens by emitting the raw source between named nodes.
        if n.start_byte() > prev_end {
            let gap = &source[prev_end..n.start_byte()];
            if !gap.iter().all(|b| b.is_ascii_whitespace()) {
                let content = String::from_utf8_lossy(gap).into_owned();
                push_text_piece(
                    &mut out,
                    &mut pending_text,
                    prev_end,
                    n.start_byte(),
                    point_at(line_starts, prev_end),
                    point_at(line_starts, n.start_byte()),
                    content,
                );
            }
        }

        // Handle text nodes. The fast path source-slices a run of pure-leaf
        // text siblings into one `text` span. If any text node in the run
        // contains inline elements (label_reference, citation, generic_command,
        // ...), we delegate to convert_text and flatten its result so those
        // inline entities aren't buried inside the raw text bytes.
        if n.kind() == "text" {
            if !text_has_only_leaves(n) {
                flush_text(&mut out, &mut pending_text);
                let converted = convert_text(n, source, line_starts);
                if converted.kind == "text" {
                    out.push(converted);
                } else {
                    // paragraph wrapper from convert_text — flatten its children
                    // into the current sibling stream so inline label/cite/cmd
                    // nodes appear at the same level as block-level entities.
                    out.extend(converted.children);
                }
                prev_end = n.end_byte();
                i += 1;
                continue;
            }

            let mut j = i;
            let mut end_byte = n.end_byte();
            while j + 1 < raw.len()
                && raw[j + 1].kind() == "text"
                && text_has_only_leaves(raw[j + 1])
            {
                let cur_end = raw[j].end_byte();
                let next_start = raw[j + 1].start_byte();
                if next_start < cur_end {
                    break;
                }
                let gap = &source[cur_end..next_start];
                if !gap_is_mergeable_for_text(gap) {
                    break;
                }
                j += 1;
                end_byte = raw[j].end_byte();
            }
            let start_byte = n.start_byte();
            let bytes = &source[start_byte..end_byte];
            let content = String::from_utf8_lossy(bytes).into_owned();
            push_text_piece(
                &mut out,
                &mut pending_text,
                start_byte,
                end_byte,
                point_at(line_starts, start_byte),
                point_at(line_starts, end_byte),
                content,
            );
            prev_end = end_byte;
            i = j + 1;
            continue;
        }

        if n.kind() == "generic_command" {
            flush_text(&mut out, &mut pending_text);
            let mut sn = convert_command(n, source, line_starts);
            i += 1;
            consume_trailing_arg_groups(&mut sn, raw, &mut i, source, line_starts);
            out.push(sn);
            prev_end = raw[i - 1].end_byte();
            continue;
        }

        flush_text(&mut out, &mut pending_text);
        let mut sn = convert(n, source, line_starts);
        i += 1;

        // If the converted node is a paragraph whose last child is a command,
        // try to attach following sibling groups to that nested command.
        let trailing_command = matches!(sn.kind.as_str(), "paragraph")
            && sn
                .children
                .last()
                .map(|c| c.kind == "command")
                .unwrap_or(false);
        if trailing_command {
            let mut cmd = sn.children.pop().unwrap();
            consume_trailing_arg_groups(&mut cmd, raw, &mut i, source, line_starts);
            sn.children.push(cmd);
        }
        out.push(sn);
        prev_end = n.end_byte();
    }

    // Preserve any trailing punctuation inside the container bounds.
    if container_end > prev_end {
        let gap = &source[prev_end..container_end];
        if !gap.iter().all(|b| b.is_ascii_whitespace()) {
            let content = String::from_utf8_lossy(gap).into_owned();
            push_text_piece(
                &mut out,
                &mut pending_text,
                prev_end,
                container_end,
                point_at(line_starts, prev_end),
                point_at(line_starts, container_end),
                content,
            );
        }
    }

    flush_text(&mut out, &mut pending_text);
    out
}

fn consume_trailing_arg_groups(
    cmd: &mut SemNode,
    raw: &[Node],
    i: &mut usize,
    source: &[u8],
    line_starts: &[usize],
) {
    while *i < raw.len() {
        let next = raw[*i];
        // The previous element's end byte is the end of the immediately
        // preceding raw sibling (either the command itself on the first
        // iteration, or the last consumed group/text on later iterations).
        let prev_end = raw[*i - 1].end_byte();

        let next_start = next.start_byte();
        let next_end = next.end_byte();

        let attachment: Option<&str> = match next.kind() {
            "curly_group" | "curly_group_text" => Some("arg"),
            "brack_group" => Some("opt"),
            // Heuristic: a text node whose source is immediately wrapped by
            // '[' / ']' brackets, with no whitespace between the previous
            // element and the '['. Tree-sitter-latex sometimes parses
            // `\foo[opt]` as command + bare-text-"opt" (the brackets become
            // anonymous tokens), losing the brack_group wrapper.
            "text" => {
                let bracketed = next_start > 0
                    && next_end < source.len()
                    && source[next_start - 1] == b'['
                    && source[next_end] == b']';
                let adjacent = next_start.saturating_sub(1) == prev_end;
                if bracketed && adjacent {
                    Some("opt")
                } else {
                    break;
                }
            }
            _ => break,
        };

        let inner: Vec<SemNode> = if next.kind() == "text" {
            // For the bracketed-text case, just convert the text node and put
            // it inside the opt wrapper.
            vec![convert(next, source, line_starts)]
        } else {
            unwrap_group(next, source, line_starts)
        };

        cmd.children.push(
            SemNode::synthetic(
                attachment.unwrap(),
                (next.start_position().row, next.start_position().column),
                (next.end_position().row, next.end_position().column),
            )
            .with_children(inner),
        );
        *i += 1;
    }
}

/// Recursively descend into a "container" node (curly_group, curly_group_text,
/// etc.) and collect its converted named children, but skip the container
/// itself. Used for `arg` content where we don't want a nested wrapper.
fn unwrap_group(group: Node, source: &[u8], line_starts: &[usize]) -> Vec<SemNode> {
    let raw = collect_named(group);
    convert_block_children(&raw, source, line_starts, Some(inner_bounds(group, source)))
}

// ---------- entry --------------------------------------------------------

/// Build a semantic tree from the tree-sitter root node.
pub fn build(root: Node, source: &[u8]) -> SemNode {
    let ls = line_starts(source);
    convert(root, source, &ls)
}

fn convert(node: Node, source: &[u8], line_starts: &[usize]) -> SemNode {
    match node.kind() {
        "source_file" => SemNode::new("document", node).with_children(convert_flow_children(
            node,
            source,
            line_starts,
        )),
        "generic_environment" => convert_environment(node, source, line_starts, "environment"),
        "math_environment" => convert_environment(node, source, line_starts, "math_environment"),
        "generic_command" => convert_command(node, source, line_starts),
        "section" | "subsection" | "subsubsection" | "subsubsubsection" | "paragraph"
        | "subparagraph" | "chapter" | "part" => convert_section(node, source, line_starts),
        "title_declaration" => decl_with_field(node, source, "title", "text"),
        "author_declaration" => decl_with_field(node, source, "author", "authors"),
        "class_include" => decl_with_field(node, source, "documentclass", "path"),
        "package_include" => decl_with_field(node, source, "usepackage", "paths"),
        "citation" => convert_citation(node, source),
        "label_definition" => convert_label_def(node, source),
        "label_reference" => convert_label_ref(node, source),
        "inline_formula" => convert_math(node, source, "inline_math"),
        "displayed_equation" | "displayed_formula" => convert_math(node, source, "display_math"),
        "line_comment" | "block_comment" => convert_comment(node, source),
        "text" => convert_text(node, source, line_starts),
        "word" => convert_word(node, source),
        "value_literal" => convert_word(node, source),
        "counter_declaration"
        | "counter_within_declaration"
        | "counter_without_declaration"
        | "counter_value"
        | "counter_definition"
        | "counter_addition"
        | "counter_increment"
        | "counter_typesetting" => convert_counter_command(node, source),
        // Structural wrappers that occasionally appear at top level get
        // unwrapped if they have one child, otherwise pass through as raw.
        _ => convert_raw(node, source, line_starts),
    }
}

// ---------- specific converters ------------------------------------------

fn convert_environment(
    node: Node,
    source: &[u8],
    line_starts: &[usize],
    out_kind: &str,
) -> SemNode {
    let mut sn = SemNode::new(out_kind, node);

    let begin_node = node.child_by_field_name("begin");
    let end_node = node.child_by_field_name("end");

    if let Some(begin) = begin_node {
        if let Some(name) = field_inner(begin, "name", source) {
            sn = sn.attr("name", name);
        }
        if let Some(opts) = field_inner(begin, "options", source) {
            sn = sn.attr("title", opts);
        }
    }

    // Collect body children (everything except begin/end), then run them
    // through the block-level merger so trailing sibling groups attach to a
    // preceding command. Bounds exclude the \begin{} / \end{} delimiters so
    // their source bytes don't leak into the body as gap-text.
    let mut body_raw: Vec<Node> = Vec::new();
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        match child.kind() {
            "begin" | "end" => continue,
            _ => body_raw.push(child),
        }
    }
    let bounds_start = begin_node
        .map(|b| b.end_byte())
        .unwrap_or(node.start_byte());
    let bounds_end = end_node.map(|e| e.start_byte()).unwrap_or(node.end_byte());
    sn.children = convert_block_children(
        &body_raw,
        source,
        line_starts,
        Some((bounds_start, bounds_end)),
    );

    sn
}

fn convert_command(node: Node, source: &[u8], line_starts: &[usize]) -> SemNode {
    let mut sn = SemNode::new("command", node);

    if let Some(cmd) = node.child_by_field_name("command") {
        let raw = raw_text(cmd, source);
        sn = sn.attr("name", raw.trim_start_matches('\\'));
    }

    // Walk children with a cursor so we can see field names. Each curly_group
    // child becomes an `arg`, each brack_group child becomes an `opt`. The
    // command_name child is already captured above.
    let mut cursor = node.walk();
    if cursor.goto_first_child() {
        loop {
            let cnode = cursor.node();
            if cnode.is_named() && cnode.kind() != "command_name" {
                let wrapper_kind = match cnode.kind() {
                    "curly_group"
                    | "curly_group_text"
                    | "curly_group_path"
                    | "curly_group_command_name" => Some("arg"),
                    "brack_group" => Some("opt"),
                    _ => None,
                };
                match wrapper_kind {
                    Some(k) => {
                        let inner = unwrap_group(cnode, source, line_starts);
                        sn.children.push(
                            SemNode::synthetic(
                                k,
                                (cnode.start_position().row, cnode.start_position().column),
                                (cnode.end_position().row, cnode.end_position().column),
                            )
                            .with_children(inner),
                        );
                    }
                    None => sn.children.push(convert(cnode, source, line_starts)),
                }
            }
            if !cursor.goto_next_sibling() {
                break;
            }
        }
    }

    sn
}

fn convert_section(node: Node, source: &[u8], line_starts: &[usize]) -> SemNode {
    let kind = node.kind();
    let mut sn = SemNode::new("section", node).attr("name", kind);

    if let Some(title) = field_inner(node, "text", source) {
        sn = sn.attr("title", title);
    }

    let title_field = node.child_by_field_name("text");
    let title_id = title_field.map(|t| t.id());
    let mut body_raw: Vec<Node> = Vec::new();
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if Some(child.id()) == title_id {
            continue;
        }
        body_raw.push(child);
    }
    // Start the body bounds after the title group so the literal `\section{...}`
    // bytes don't leak into the body as gap-text. If the grammar didn't expose
    // a title field, fall back to the section start.
    let bounds_start = title_field
        .map(|t| t.end_byte())
        .unwrap_or(node.start_byte());
    sn.children = convert_block_children(
        &body_raw,
        source,
        line_starts,
        Some((bounds_start, node.end_byte())),
    );

    sn
}

fn decl_with_field(node: Node, source: &[u8], out_kind: &str, field: &str) -> SemNode {
    let mut sn = SemNode::new(out_kind, node);
    if let Some(text) = field_inner(node, field, source) {
        let cleaned = text.split_whitespace().collect::<Vec<_>>().join(" ");
        sn = sn.attr("text", cleaned);
    }
    sn
}

fn convert_citation(node: Node, source: &[u8]) -> SemNode {
    let mut sn = SemNode::new("citation", node);
    if let Some(keys) = field_inner(node, "keys", source) {
        let cleaned: Vec<String> = keys
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        sn = sn.attr("keys", cleaned.join(","));
    }
    sn
}

fn convert_label_def(node: Node, source: &[u8]) -> SemNode {
    let mut sn = SemNode::new("label_def", node);
    if let Some(name) = field_inner(node, "name", source) {
        sn = sn.attr("name", name);
    }
    sn
}

fn convert_label_ref(node: Node, source: &[u8]) -> SemNode {
    let mut sn = SemNode::new("label_ref", node);
    if let Some(names) = field_inner(node, "names", source) {
        let cleaned: Vec<String> = names
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        sn = sn.attr("names", cleaned.join(","));
    }
    sn
}

fn convert_math(node: Node, source: &[u8], out_kind: &str) -> SemNode {
    // Strip the surrounding $...$ / \[...\] / etc. Use the source range; the
    // grammar varies on how it tags the delimiters, so a conservative trim of
    // outer dollar signs works for inline math.
    let raw = raw_text(node, source);
    let trimmed = raw.trim();
    let inner = trimmed
        .strip_prefix("$$")
        .and_then(|s| s.strip_suffix("$$"))
        .or_else(|| trimmed.strip_prefix('$').and_then(|s| s.strip_suffix('$')))
        .or_else(|| {
            trimmed
                .strip_prefix("\\[")
                .and_then(|s| s.strip_suffix("\\]"))
        })
        .or_else(|| {
            trimmed
                .strip_prefix("\\(")
                .and_then(|s| s.strip_suffix("\\)"))
        })
        .unwrap_or(trimmed);
    SemNode::new(out_kind, node).attr("text", inner.trim())
}

fn convert_comment(node: Node, source: &[u8]) -> SemNode {
    let raw = raw_text(node, source);
    let body = raw.trim_start_matches('%').trim_end_matches('\n').trim();
    SemNode::new("comment", node).attr("text", body)
}

fn command_name(node: Node, source: &[u8]) -> Option<(String, bool)> {
    let cmd = node.child_by_field_name("command")?;
    let raw = raw_text(cmd, source);
    let trimmed = raw.trim_start_matches('\\');
    if let Some(name) = trimmed.strip_suffix('*') {
        Some((name.to_string(), true))
    } else {
        Some((trimmed.to_string(), false))
    }
}

fn convert_counter_command(node: Node, source: &[u8]) -> SemNode {
    let mut sn = SemNode::new("command", node);

    if let Some((name, star)) = command_name(node, source) {
        sn = sn.attr("name", name);
        if star {
            sn = sn.attr("star", "true");
        }
    }

    for field in ["counter", "supercounter", "value"] {
        if let Some(value) = field_inner(node, field, source) {
            sn = sn.attr(field, value);
        }
    }

    sn
}

fn convert_word(node: Node, source: &[u8]) -> SemNode {
    let mut sn = SemNode {
        kind: node.kind().to_string(),
        provenance: None,
        attrs: Vec::new(),
        start: (node.start_position().row, node.start_position().column),
        end: (node.end_position().row, node.end_position().column),
        children: Vec::new(),
        computed_number: None,
    };

    let text = raw_text(node, source);
    let value: String = text.chars().collect();
    if !value.trim().is_empty() {
        sn = sn.attr("text", value);
    }
    sn
}

/// Convert a `text` node, collapsing runs of word/operator/letter leaves into
/// `text` spans (preserving original spacing by slicing the source) and
/// converting interleaved inline elements (commands, citations, etc.).
fn convert_text(node: Node, source: &[u8], line_starts: &[usize]) -> SemNode {
    const LEAF_KINDS: &[&str] = &[
        "word",
        "operator",
        "letter",
        "punctuation",
        "superscript",
        "subscript",
    ];

    // Collect named children with their classification so we can look ahead
    // when flushing a run (we want to capture trailing horizontal whitespace
    // up to the next sibling, so " " before "\\emph" doesn't get dropped).
    let mut entries: Vec<(Node, bool)> = Vec::new();
    let mut cursor = node.walk();
    if cursor.goto_first_child() {
        loop {
            let cnode = cursor.node();
            if cnode.is_named() {
                let is_leaf = LEAF_KINDS.contains(&cnode.kind());
                entries.push((cnode, is_leaf));
            }
            if !cursor.goto_next_sibling() {
                break;
            }
        }
    }

    let parent_end = node.end_byte();
    let mut children: Vec<SemNode> = Vec::new();

    let mut i = 0;
    while i < entries.len() {
        if entries[i].1 {
            let run_start = i;
            while i < entries.len() && entries[i].1 {
                i += 1;
            }
            let run_end = i - 1;

            let first = entries[run_start].0;
            let last = entries[run_end].0;
            let limit = if i < entries.len() {
                entries[i].0.start_byte()
            } else {
                parent_end
            };

            // Extend past last leaf to include trailing spaces/tabs (not
            // newlines), but never past the next sibling.
            let mut end = last.end_byte();
            while end < limit && (source[end] == b' ' || source[end] == b'\t') {
                end += 1;
            }

            let bytes = &source[first.start_byte()..end];
            let text = String::from_utf8_lossy(bytes).into_owned();
            children.push(
                SemNode::synthetic(
                    "text",
                    (first.start_position().row, first.start_position().column),
                    (last.end_position().row, last.end_position().column),
                )
                .attr("content", text),
            );
        } else {
            children.push(convert(entries[i].0, source, line_starts));
            i += 1;
        }
    }

    // If there's only a single text span, unwrap the paragraph wrapper.
    if children.len() == 1 && children[0].kind == "text" {
        let mut only = children.into_iter().next().unwrap();
        only.start = (node.start_position().row, node.start_position().column);
        only.end = (node.end_position().row, node.end_position().column);
        return only;
    }

    SemNode::new("paragraph", node).with_children(children)
}

fn convert_raw(node: Node, source: &[u8], line_starts: &[usize]) -> SemNode {
    let kind = format!("raw:{}", node.kind());
    // For group-like wrappers, preserve punctuation inside the delimiters.
    let raw = collect_named(node);
    let children = match node.kind() {
        "curly_group"
        | "curly_group_text"
        | "curly_group_path"
        | "curly_group_label"
        | "curly_group_path_list"
        | "curly_group_text_list"
        | "curly_group_label_list"
        | "curly_group_author_list"
        | "curly_group_command_name"
        | "brack_group"
        | "brack_group_text"
        | "brack_group_argc"
        | "brack_group_key_value" => {
            convert_block_children(&raw, source, line_starts, Some(inner_bounds(node, source)))
        }
        _ => convert_block_children(&raw, source, line_starts, None),
    };

    // Common transparent wrappers: if a structural group has exactly one child
    // and no semantic identity of its own, unwrap it. This stops the output
    // from being littered with single-child curly_group_text wrappers.
    const TRANSPARENT: &[&str] = &[
        "curly_group",
        "curly_group_text",
        "curly_group_word",
        "curly_group_value",
        "curly_group_path",
        "curly_group_label",
        "curly_group_path_list",
        "curly_group_text_list",
        "curly_group_label_list",
        "curly_group_author_list",
        "curly_group_command_name",
        "brack_group",
        "brack_group_text",
        "brack_group_argc",
        "brack_group_key_value",
    ];
    if TRANSPARENT.contains(&node.kind()) && children.len() == 1 {
        return children.into_iter().next().unwrap();
    }

    let mut sn = SemNode::new(&kind, node);
    // For zero-child raw nodes that aren't recognized, keep their text so the
    // user sees something useful.
    if children.is_empty() {
        let text = raw_text(node, source);
        let preview: String = text.chars().take(60).collect();
        if !preview.trim().is_empty() {
            sn = sn.attr("text", preview);
        }
    }
    sn.children = children;
    sn
}

// ---------- printers -----------------------------------------------------

pub fn print_indented(root: &SemNode, show_ranges: bool) -> String {
    let mut out = String::new();
    print_node(root, 0, show_ranges, &mut out);
    out
}

fn print_node(n: &SemNode, depth: usize, show_ranges: bool, out: &mut String) {
    for _ in 0..depth {
        out.push_str("  ");
    }
    out.push_str(&n.kind);

    if let Some(p) = &n.provenance {
        let _ = write!(out, " provenance.input={}", quote(&p.input));
        let _ = write!(out, " provenance.filename={}", quote(&p.filename));
        let _ = write!(out, " provenance.hash={}", quote(&p.hash));
        let _ = write!(out, " provenance.hash_algo={}", quote(&p.hash_algo));
        let _ = write!(out, " provenance.read_at={}", quote(&p.read_at));
        let _ = write!(out, " provenance.tool.name={}", quote(&p.tool.name));
        let _ = write!(out, " provenance.tool.version={}", quote(&p.tool.version));
        if let Some(ns) = &p.ns {
            let _ = write!(out, " provenance.ns={}", quote(ns));
        }
        if let Some(inputs) = &p.inputs {
            let _ = write!(out, " provenance.inputs={}", inputs.len());
        }
    }

    for (k, v) in &n.attrs {
        let _ = write!(out, " {}={}", k, quote(v));
    }
    if show_ranges {
        let _ = write!(
            out,
            " @{}:{}-{}:{}",
            n.start.0 + 1,
            n.start.1,
            n.end.0 + 1,
            n.end.1
        );
    }
    out.push('\n');
    for c in &n.children {
        print_node(c, depth + 1, show_ranges, out);
    }
}

/// Identify characters in a string requiring escaping and escape them.
fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
