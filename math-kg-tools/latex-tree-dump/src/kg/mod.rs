//! Knowledge-graph builder over the semantic tree produced by
//! [`crate::semantic`].
//!
//! The graph has two layers:
//! * **Entities** — every block- or inline-level construct we care about gets a
//!   stable id, a kind, optional name/title/label, an aggregated text content,
//!   and source range.  Pure presentational layers (text spans, paragraph
//!   wrappers, raw-fallback nodes) are *not* entities; their text feeds into
//!   the nearest entity ancestor's `content`.
//! * **Relations** — `contains`, `follows`, `refers_to` (and optionally
//!   `cites`).  `contains` mirrors the surviving entity tree; `follows`
//!   connects consecutive entity siblings under the same parent; `refers_to`
//!   resolves `\\ref{x}` against `\\label{x}`.

mod d2;
mod dot;
mod render;

pub use d2::render_d2;
pub use dot::render_dot;
pub use render::D2Options;

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::semantic::SemNode;

// ---------- ID generation -----------------------------------------------

/// Pluggable strategy for producing entity ids.  Swap in a content-hash
/// generator later without touching the builder.
pub trait IdGenerator {
    fn next(&mut self, kind: &str, node: &SemNode) -> EntityId;

    fn set_namespace(&mut self, _ns: &str) {}
}

pub type EntityId = String;

/// Default sequential generator.  Produces `E00001`, `E00002`, ... in DFS
/// document order.
pub struct SequentialIdGen {
    current_ns: String,
    counters: HashMap<String, u64>,
    width: usize,
}

impl SequentialIdGen {
    pub fn new() -> Self {
        Self {
            current_ns: String::new(),
            counters: HashMap::new(),
            width: 5,
        }
    }
}

impl Default for SequentialIdGen {
    fn default() -> Self {
        Self::new()
    }
}

impl IdGenerator for SequentialIdGen {
    fn set_namespace(&mut self, ns: &str) {
        self.current_ns = ns.to_string();
        self.counters.entry(self.current_ns.clone()).or_insert(0);
    }

    fn next(&mut self, _kind: &str, _node: &SemNode) -> EntityId {
        let c = self.counters.entry(self.current_ns.clone()).or_insert(0);
        *c += 1;
        if self.current_ns.is_empty() {
            format!("E{:0width$}", *c, width = self.width)
        } else {
            format!("{}:E{:0width$}", self.current_ns, *c, width = self.width)
        }
    }
}

// ---------- data model --------------------------------------------------

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct Entity {
    pub id: EntityId,
    /// Top-level kind: "document", "section", "environment", "inline_math",
    /// "display_math", "label_def", "label_ref", "citation", "command".
    pub kind: String,
    /// Refinement of `kind` when meaningful: section name ("section",
    /// "chapter"), environment name ("theorem", "example"), command name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subkind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Direct text content of this entity, *not* including text inside nested
    /// child entities.  For math/citation/label entities this is the raw
    /// payload (math text, cite keys, label name).  Whitespace-collapsed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// All `\\label{...}` names defined directly inside this entity (not in
    /// nested entities).  Useful for cross-referencing without walking the
    /// contains tree.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub labels: Vec<String>,
    pub start: (usize, usize),
    pub end: (usize, usize),
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent: Option<EntityId>,
    pub depth: usize,

    pub computed_number: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct Relation {
    /// "contains" | "follows" | "refers_to" | "cites"
    pub kind: String,
    pub from: EntityId,
    pub to: String,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct DanglingRef {
    pub from: EntityId,
    pub label: String,
}

#[derive(Debug, Serialize, Deserialize, Default, Clone)]
pub struct KnowledgeGraph {
    pub entities: Vec<Entity>,
    pub relations: Vec<Relation>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub dangling_refs: Vec<DanglingRef>,
}

// ---------- builder configuration ---------------------------------------

#[derive(Debug, Clone)]
pub struct BuildOptions {
    /// Surface inline `\\command` nodes as their own entities.  Off by default
    /// — most prose-level commands (`\\emph`, `\\textbf`, `\\index`) are noise
    /// for the KG.  When on, every `command` node becomes an entity with
    /// `kind="command"` and `subkind` set to the command name.
    pub inline_commands: bool,
    /// Emit `cites` relations to external (non-entity) cite keys.
    pub cites: bool,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            inline_commands: false,
            cites: true,
        }
    }
}

// ---------- entity classification ---------------------------------------

fn entity_kind(node: &SemNode, opts: &BuildOptions) -> Option<&'static str> {
    match node.kind.as_str() {
        "document" => Some("document"),
        "section" => Some("section"),
        "environment" | "math_environment" => Some("environment"),
        "inline_math" => Some("inline_math"),
        "display_math" => Some("display_math"),
        "label_def" => Some("label_def"),
        "label_ref" => Some("label_ref"),
        "citation" => Some("citation"),
        "title" | "author" | "documentclass" | "usepackage" => Some("declaration"),
        "command" if opts.inline_commands => Some("command"),
        _ => None,
    }
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Aggregate text from `node`'s subtree, stopping at any descendant entity.
/// Used for the `content` field of block-like entities (section / environment).
fn aggregate_direct_text(node: &SemNode, opts: &BuildOptions, out: &mut String) {
    for child in &node.children {
        if entity_kind(child, opts).is_some() {
            // child is its own entity; skip its subtree.
            continue;
        }
        match child.kind.as_str() {
            "text" => {
                if let Some(c) = child.lookup_attribute("content") {
                    if !out.is_empty() && !out.ends_with(' ') {
                        out.push(' ');
                    }
                    out.push_str(&c);
                }
            }
            // Recurse through transparent wrappers and inline non-entity nodes.
            _ => aggregate_direct_text(child, opts, out),
        }
    }
}

// ---------- builder -----------------------------------------------------

pub struct Builder<'a, G: IdGenerator> {
    opts: BuildOptions,
    ids: &'a mut G,
    ns: String,
    kg: KnowledgeGraph,
    /// label_name -> entity_id of the corresponding label_def
    label_index: HashMap<String, EntityId>,
}

impl<'a, G: IdGenerator> Builder<'a, G> {
    pub fn new(opts: BuildOptions, ids: &'a mut G) -> Self {
        Self {
            opts,
            ids,
            ns: String::new(),
            kg: KnowledgeGraph::default(),
            label_index: HashMap::new(),
        }
    }

    pub fn with_namespace(mut self, ns: impl Into<String>) -> Self {
        self.ns = ns.into();
        self.ids.set_namespace(&self.ns);
        self
    }

    pub fn build(mut self, root: &SemNode) -> KnowledgeGraph {
        self.ids.set_namespace(&self.ns);
        self.visit(root, None, 0);
        self.resolve_refs();
        self.kg
    }

    /// Returns the id this node was emitted under, if any.  Used so the
    /// follows-relation pass can connect consecutive entity siblings.
    fn visit(
        &mut self,
        node: &SemNode,
        parent: Option<&EntityId>,
        depth: usize,
    ) -> Option<EntityId> {
        if node.kind == "file" {
            // Non-entity wrapper for merged multi-file documents.
            let prev = self.ns.clone();
            if let Some(ns) = node.lookup_attribute("ns") {
                self.ns = ns.to_string();
                self.ids.set_namespace(&self.ns);
            }
            // Behave like a normal non-entity wrapper (emit follows edges for
            // consecutive entity siblings) but under the file namespace.
            let mut last: Option<EntityId> = None;
            for child in &node.children {
                if let Some(id) = self.visit(child, parent, depth) {
                    if let Some(prev) = last.as_ref() {
                        self.kg.relations.push(Relation {
                            kind: "follows".into(),
                            from: id.clone(),
                            to: prev.clone(),
                        });
                    }
                    last = Some(id);
                }
            }
            self.ns = prev;
            self.ids.set_namespace(&self.ns);
            return None;
        }

        let ek = entity_kind(node, &self.opts);
        if ek.is_none() {
            // Pass-through: walk children with the *current* parent so that
            // entities nested under a non-entity wrapper (e.g. inline math
            // inside a paragraph) attach to the nearest enclosing block.
            let mut last: Option<EntityId> = None;
            for child in &node.children {
                if let Some(id) = self.visit(child, parent, depth) {
                    if let Some(prev) = last.as_ref() {
                        // siblings under a non-entity wrapper still share the
                        // same enclosing entity, so order them via follows.
                        self.kg.relations.push(Relation {
                            kind: "follows".into(),
                            from: id.clone(),
                            to: prev.clone(),
                        });
                    }
                    last = Some(id);
                }
            }
            return None;
        }

        let kind = ek.unwrap();
        let id = self.ids.next(kind, node);

        let mut entity = Entity {
            id: id.clone(),
            kind: kind.to_string(),
            subkind: None,
            title: None,
            content: None,
            labels: Vec::new(),
            start: node.start,
            end: node.end,
            parent: parent.cloned(),
            depth,
            computed_number: node.computed_number.clone(),
        };

        // Per-kind attribute extraction.
        match kind {
            "section" => {
                entity.subkind = node.lookup_attribute("name").map(|s| s.to_string());
                entity.title = node.lookup_attribute("title").map(|s| s.to_string());
                let mut buf = String::new();
                aggregate_direct_text(node, &self.opts, &mut buf);
                let c = collapse_ws(&buf);
                if !c.is_empty() {
                    entity.content = Some(c);
                }
            }
            "environment" => {
                entity.subkind = node.lookup_attribute("name").map(|s| s.to_string());
                entity.title = node.lookup_attribute("title").map(|s| s.to_string());
                let mut buf = String::new();
                aggregate_direct_text(node, &self.opts, &mut buf);
                let c = collapse_ws(&buf);
                if !c.is_empty() {
                    entity.content = Some(c);
                }
            }
            "inline_math" | "display_math" => {
                entity.content = node.lookup_attribute("text").map(|s| s.to_string());
            }
            "label_def" => {
                let n = node
                    .lookup_attribute("name")
                    .unwrap_or("".to_string())
                    .to_string();
                entity.content = Some(n.clone());
                self.label_index.insert(n, id.clone());
            }
            "label_ref" => {
                entity.content = node.lookup_attribute("names").map(|s| s.to_string());
            }
            "citation" => {
                entity.content = node.lookup_attribute("keys").map(|s| s.to_string());
            }
            "declaration" => {
                entity.subkind = Some(node.kind.clone());
                entity.content = node
                    .lookup_attribute("text")
                    .or_else(|| node.lookup_attribute("authors"))
                    .or_else(|| node.lookup_attribute("paths"))
                    .or_else(|| node.lookup_attribute("path"))
                    .map(|s| s.to_string());
            }
            "command" => {
                entity.subkind = node.lookup_attribute("name").map(|s| s.to_string());
                let mut buf = String::new();
                aggregate_direct_text(node, &self.opts, &mut buf);
                let c = collapse_ws(&buf);
                if !c.is_empty() {
                    entity.content = Some(c);
                }
            }
            "document" => { /* no extra attrs */ }
            _ => {}
        }

        self.kg.entities.push(entity);

        if let Some(p) = parent {
            self.kg.relations.push(Relation {
                kind: "contains".into(),
                from: p.clone(),
                to: id.clone(),
            });
        }

        // Recurse into children with this entity as the new parent.
        let mut last: Option<EntityId> = None;
        let mut direct_labels: Vec<String> = Vec::new();
        for child in &node.children {
            // Capture direct label names (for the entity's `labels` vector)
            // while still letting label_def be its own entity.
            if child.kind == "label_def" {
                if let Some(n) = child.lookup_attribute("name") {
                    direct_labels.push(n.to_string());
                }
            }
            if let Some(child_id) = self.visit(child, Some(&id), depth + 1) {
                if let Some(prev) = last.as_ref() {
                    self.kg.relations.push(Relation {
                        kind: "follows".into(),
                        from: child_id.clone(),
                        to: prev.clone(),
                    });
                }
                last = Some(child_id);
            }
        }
        if !direct_labels.is_empty() {
            // entity was already pushed; mutate it in place
            if let Some(e) = self.kg.entities.iter_mut().find(|e| e.id == id) {
                e.labels = direct_labels;
            }
        }

        // citation -> external `cites` edges
        if kind == "citation" && self.opts.cites {
            if let Some(keys) = node.lookup_attribute("keys") {
                for k in keys.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    self.kg.relations.push(Relation {
                        kind: "cites".into(),
                        from: id.clone(),
                        to: format!("cite:{}", k),
                    });
                }
            }
        }

        Some(id)
    }

    fn resolve_refs(&mut self) {
        let mut new_relations: Vec<Relation> = Vec::new();
        let mut dangling: Vec<DanglingRef> = Vec::new();

        for entity in &self.kg.entities {
            if entity.kind != "label_ref" {
                continue;
            }
            let names = match &entity.content {
                Some(c) => c.clone(),
                None => continue,
            };
            for name in names.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                match self.label_index.get(name) {
                    Some(target) => new_relations.push(Relation {
                        kind: "refers_to".into(),
                        from: entity.id.clone(),
                        to: target.clone(),
                    }),
                    None => dangling.push(DanglingRef {
                        from: entity.id.clone(),
                        label: name.to_string(),
                    }),
                }
            }
        }

        self.kg.relations.extend(new_relations);
        self.kg.dangling_refs.extend(dangling);
    }
}
