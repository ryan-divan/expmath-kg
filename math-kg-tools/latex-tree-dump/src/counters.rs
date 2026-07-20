use std::collections::{HashMap, HashSet, VecDeque};

use crate::{
    files::{find_file_in_document, find_file_in_document_mut, walk_file_for_includes},
    semantic::SemNode,
};

/// Model TeX counters as mutable state plus the reset relationships between
/// counters. A counter's stored value matches LaTeX's internal default: zero.
struct CounterState {
    values: HashMap<String, i32>,
    reset_parent: HashMap<String, Option<String>>,
    reset_children: HashMap<String, Vec<String>>,
}

impl CounterState {
    fn new() -> Self {
        Self {
            values: HashMap::new(),
            reset_parent: HashMap::new(),
            reset_children: HashMap::new(),
        }
    }

    fn ensure_counter(&mut self, name: &str) {
        self.values.entry(name.to_string()).or_insert(0);
        self.reset_parent.entry(name.to_string()).or_insert(None);
        self.reset_children.entry(name.to_string()).or_default();
    }

    fn define_counter(&mut self, name: &str, parent: Option<&str>) {
        self.ensure_counter(name);
        if let Some(value) = self.values.get_mut(name) {
            *value = 0;
        }
        self.set_parent(name, parent);
    }

    fn has_counter(&self, name: &str) -> bool {
        self.values.contains_key(name)
    }

    fn set_parent(&mut self, child: &str, parent: Option<&str>) {
        self.ensure_counter(child);

        if let Some(old_parent) = self.reset_parent.get(child).cloned().flatten() {
            if let Some(children) = self.reset_children.get_mut(&old_parent) {
                children.retain(|name| name != child);
            }
        }

        let new_parent = parent.map(str::to_string);
        if let Some(ref parent_name) = new_parent {
            self.ensure_counter(parent_name);
            let children = self.reset_children.entry(parent_name.clone()).or_default();
            if !children.iter().any(|name| name == child) {
                children.push(child.to_string());
            }
        }

        self.reset_parent.insert(child.to_string(), new_parent);
    }

    fn descendants(&self, name: &str) -> Vec<String> {
        let mut seen: HashSet<String> = HashSet::new();
        let mut out: Vec<String> = Vec::new();
        let mut queue: VecDeque<String> = self
            .reset_children
            .get(name)
            .cloned()
            .unwrap_or_default()
            .into();

        while let Some(child) = queue.pop_front() {
            if !seen.insert(child.clone()) {
                continue;
            }
            if let Some(grandchildren) = self.reset_children.get(&child) {
                for grandchild in grandchildren {
                    queue.push_back(grandchild.clone());
                }
            }
            out.push(child);
        }

        out
    }

    fn reset_descendants(&mut self, name: &str) {
        for child in self.descendants(name) {
            if let Some(value) = self.values.get_mut(&child) {
                *value = 0;
            }
        }
    }

    fn tick(&mut self, name: &str) -> Option<i32> {
        self.ensure_counter(name);
        let next = {
            let value = self.values.get_mut(name)?;
            *value += 1;
            *value
        };
        self.reset_descendants(name);
        Some(next)
    }

    fn tick_existing(&mut self, name: &str) -> Option<i32> {
        if !self.has_counter(name) {
            return None;
        }
        self.tick(name)
    }

    fn set(&mut self, name: &str, value: i32) {
        self.ensure_counter(name);
        if let Some(slot) = self.values.get_mut(name) {
            *slot = value;
        }
    }

    fn add(&mut self, name: &str, value: i32) {
        self.ensure_counter(name);
        if let Some(slot) = self.values.get_mut(name) {
            *slot += value;
        }
    }

    fn reconstruct(&self, name: &str) -> Option<String> {
        let mut seen = HashSet::new();
        self.reconstruct_parts(name, &mut seen)
            .map(|parts| parts.join("."))
    }

    fn reconstruct_parts(&self, name: &str, seen: &mut HashSet<String>) -> Option<Vec<String>> {
        if !seen.insert(name.to_string()) {
            return None;
        }

        let value = *self.values.get(name)?;
        let mut parts = match self.reset_parent.get(name) {
            Some(Some(parent)) => self.reconstruct_parts(parent, seen)?,
            _ => Vec::new(),
        };
        parts.push(value.to_string());

        seen.remove(name);
        Some(parts)
    }
}

fn add_default_counter(state: &mut CounterState, name: &str, parent: Option<&str>) {
    state.define_counter(name, parent);
}

/// Create the counter hierarchy for a given documentclass. Three are provided
/// with defaults: book, report, and article. Unknown classes fall back to the
/// article-style section hierarchy.
fn setup_counter_hierarchy(document_class: &str) -> CounterState {
    let mut state = CounterState::new();

    match document_class {
        "book" | "report" => {
            add_default_counter(&mut state, "part", None);
            add_default_counter(&mut state, "chapter", None);
            add_default_counter(&mut state, "section", Some("chapter"));
            add_default_counter(&mut state, "subsection", Some("section"));
            add_default_counter(&mut state, "subsubsection", Some("subsection"));
            add_default_counter(&mut state, "paragraph", Some("subsubsection"));
            add_default_counter(&mut state, "subparagraph", Some("paragraph"));
            add_default_counter(&mut state, "equation", Some("section"));
            add_default_counter(&mut state, "figure", Some("section"));
            add_default_counter(&mut state, "table", Some("section"));
            add_default_counter(&mut state, "example", Some("section"));
            add_default_counter(&mut state, "theorem", Some("section"));
            add_default_counter(&mut state, "proof", Some("section"));
            add_default_counter(&mut state, "lemma", Some("section"));
            add_default_counter(&mut state, "remark", Some("section"));
            add_default_counter(&mut state, "proposition", Some("section"));
            add_default_counter(&mut state, "exercise", Some("section"));
            add_default_counter(&mut state, "corollary", Some("section"));
            add_default_counter(&mut state, "definition", Some("section"));
            add_default_counter(&mut state, "footnote", Some("section"));
        }
        _ => {
            add_default_counter(&mut state, "equation", None);
            add_default_counter(&mut state, "figure", None);
            add_default_counter(&mut state, "table", None);
            add_default_counter(&mut state, "footnote", None);
            add_default_counter(&mut state, "section", None);
            add_default_counter(&mut state, "subsection", Some("section"));
            add_default_counter(&mut state, "subsubsection", Some("subsection"));
            add_default_counter(&mut state, "paragraph", Some("subsubsection"));
            add_default_counter(&mut state, "subparagraph", Some("paragraph"));
        }
    }

    state
}

fn find_documentclass_text(node: &SemNode) -> Option<String> {
    if node.kind == "documentclass" {
        return node.lookup_attribute("text");
    }

    for child in &node.children {
        if let Some(class) = find_documentclass_text(child) {
            return Some(class);
        }
    }

    None
}

fn document_class_for_root(document: &SemNode, rootfile: &str) -> String {
    find_file_in_document(document, rootfile)
        .and_then(find_documentclass_text)
        .or_else(|| find_documentclass_text(document))
        .unwrap_or_else(|| "article".to_string())
}

fn parse_i32_attr(node: &SemNode, attr: &str) -> Option<i32> {
    node.lookup_attribute(attr)?.trim().parse().ok()
}

fn apply_command_mutation(node: &SemNode, counters: &mut CounterState) {
    if node.kind != "command" {
        return;
    }

    let Some(name) = node.lookup_attribute("name") else {
        return;
    };

    match name.as_str() {
        "newcounter" => {
            if let Some(counter) = node.lookup_attribute("counter") {
                let supercounter = node.lookup_attribute("supercounter");
                counters.define_counter(&counter, supercounter.as_deref());
            }
        }
        "setcounter" => {
            if let (Some(counter), Some(value)) = (
                node.lookup_attribute("counter"),
                parse_i32_attr(node, "value"),
            ) {
                counters.set(&counter, value);
            }
        }
        "addtocounter" => {
            if let (Some(counter), Some(value)) = (
                node.lookup_attribute("counter"),
                parse_i32_attr(node, "value"),
            ) {
                counters.add(&counter, value);
            }
        }
        "stepcounter" | "refstepcounter" => {
            if let Some(counter) = node.lookup_attribute("counter") {
                counters.tick(&counter);
            }
        }
        "counterwithin" => {
            if let (Some(counter), Some(supercounter)) = (
                node.lookup_attribute("counter"),
                node.lookup_attribute("supercounter"),
            ) {
                counters.ensure_counter(&counter);
                counters.set_parent(&counter, Some(&supercounter));
            }
        }
        "counterwithout" => {
            if let Some(counter) = node.lookup_attribute("counter") {
                counters.ensure_counter(&counter);
                counters.set_parent(&counter, None);
            }
        }
        _ => {}
    }
}

fn set_computed_number(node: &mut SemNode, counters: &CounterState, counter_name: &str) {
    if let Some(value) = counters.reconstruct(counter_name) {
        node.computed_number = Some(value);
    }
}

/// Walk a semantic node in document order, mutating counter state as commands
/// and numbered elements are encountered.
fn numbering_traversal(node: &mut SemNode, counters: &mut CounterState) {
    if node.kind == "section" {
        if let Some(name) = node.lookup_attribute("name") {
            if counters.tick_existing(&name).is_some() {
                set_computed_number(node, counters, &name);
            }
        }
    } else if node.kind == "environment" {
        if let Some(name) = node.lookup_attribute("name") {
            if counters.tick_existing(&name).is_some() {
                set_computed_number(node, counters, &name);
            }
        }
    } else if node.kind == "command" {
        apply_command_mutation(node, counters);
    }

    for child in &mut node.children {
        numbering_traversal(child, counters);
    }
}

fn file_children(document: &SemNode) -> bool {
    document.children.iter().any(|child| child.kind == "file")
}

pub fn calculate_element_numbers(document: &mut SemNode, rootfile: &str) {
    if !file_children(document) {
        let document_class =
            find_documentclass_text(document).unwrap_or_else(|| "article".to_string());
        let mut numbering = setup_counter_hierarchy(&document_class);
        numbering_traversal(document, &mut numbering);
        return;
    }

    let mut raw_include_queue: VecDeque<String> = vec![rootfile.to_string()].into();
    let mut ordered_filenames: Vec<String> = Vec::new();
    let mut processed_files: HashSet<String> = HashSet::new();

    // Depth-first include traversal: when we discover includes in source order,
    // push them to the front in reverse so the first include is processed next.
    while let Some(curfile) = raw_include_queue.pop_front() {
        if processed_files.contains(&curfile) {
            panic!("Circular includes detected.  Malformed LaTeX.")
        }
        let curnode = find_file_in_document(document, &curfile);
        processed_files.insert(curfile.clone());

        if let Some(node) = curnode {
            ordered_filenames.push(curfile.clone());
            let includes = walk_file_for_includes(node);
            for include in includes.into_iter().rev() {
                raw_include_queue.push_front(format!("{}.tex", include));
            }
        } else {
            println!("WARNING: {} included but not in merged JSON", curfile)
        }
    }

    // Files not reached via \input/\include tracing from the root (e.g. a
    // flat list of standalone files merged in processing order with no
    // explicit include chain between them) still get numbered, continuing
    // in document (merge) order after the files that were reached.
    for child in &document.children {
        if child.kind == "file" {
            if let Some(fname) = child.lookup_attribute("filename") {
                if !processed_files.contains(&fname) {
                    processed_files.insert(fname.clone());
                    ordered_filenames.push(fname);
                }
            }
        }
    }

    let document_class = document_class_for_root(document, rootfile);
    let mut numbering = setup_counter_hierarchy(&document_class);
    for fname in ordered_filenames {
        if let Some(node) = find_file_in_document_mut(document, &fname) {
            numbering_traversal(node, &mut numbering);
        }
    }
}
