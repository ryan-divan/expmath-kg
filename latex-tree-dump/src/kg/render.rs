use std::collections::{HashMap, HashSet};

use super::{Entity, KnowledgeGraph};

// Shared label helpers ----------------------------------------------------

pub(in crate::kg) fn label_for(e: &Entity, max: usize) -> String {
    let raw = match (e.kind.as_str(), e.subkind.as_deref(), e.title.as_deref()) {
        ("section", Some(level), Some(title)) => {
            format!("{}: {}", section_level_label(level), title)
        }
        ("section", _, Some(title)) => format!("section: {}", title),
        ("environment", Some(env), Some(title)) => format!("{}: {}", env, title),
        ("environment", Some(env), None) => env.to_string(),
        ("environment", None, Some(title)) => title.to_string(),
        ("document", _, _) => "document".to_string(),
        _ => e.kind.clone(),
    };
    truncate(&raw, max)
}

fn section_level_label(level: &str) -> String {
    match level {
        "chapter" => "chapter".to_string(),
        "part" => "part".to_string(),
        "1" => "section".to_string(),
        "2" => "subsection".to_string(),
        "3" => "subsubsection".to_string(),
        "4" => "subsubsubsection".to_string(),
        "para" => "paragraph".to_string(),
        "subpara" => "subparagraph".to_string(),
        other => format!("section[{}]", other),
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let head: String = s.chars().take(n.saturating_sub(1)).collect();
        format!("{}…", head)
    }
}

pub(in crate::kg) fn sanitize_id(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_alphanumeric() { c } else { '_' })
        .collect()
}

// Rendering shared structure ---------------------------------------------

/// Compute the rendered-tree skeleton: which entities are roots, which are
/// children of which (only counting render_kinds entities), nearest rendered
/// ancestor for every entity, and a fully-qualified D2-style id path for
/// every rendered entity.
pub(in crate::kg) struct RenderTree<'a> {
    pub(in crate::kg) by_id: HashMap<&'a str, &'a Entity>,
    pub(in crate::kg) nearest_rendered: HashMap<&'a str, &'a str>,
    pub(in crate::kg) children_of: HashMap<&'a str, Vec<&'a Entity>>,
    pub(in crate::kg) roots: Vec<&'a Entity>,
    pub(in crate::kg) qualified: HashMap<&'a str, String>,
    pub(in crate::kg) render_set: HashSet<&'a str>,
}

pub(in crate::kg) fn build_render_tree<'a>(
    kg: &'a KnowledgeGraph,
    render_kinds: &'a [String],
) -> RenderTree<'a> {
    let render_set: HashSet<&str> = render_kinds.iter().map(|s| s.as_str()).collect();
    let by_id: HashMap<&str, &Entity> = kg.entities.iter().map(|e| (e.id.as_str(), e)).collect();

    let nearest_rendered: HashMap<&str, &str> = kg
        .entities
        .iter()
        .map(|e| {
            let mut cur = Some(e);
            while let Some(c) = cur {
                if render_set.contains(c.kind.as_str()) {
                    return (e.id.as_str(), c.id.as_str());
                }
                cur = c
                    .parent
                    .as_ref()
                    .and_then(|p| by_id.get(p.as_str()).copied());
            }
            (e.id.as_str(), e.id.as_str())
        })
        .collect();

    let mut children_of: HashMap<&str, Vec<&Entity>> = HashMap::new();
    let mut roots: Vec<&Entity> = Vec::new();
    for e in &kg.entities {
        if !render_set.contains(e.kind.as_str()) {
            continue;
        }
        match &e.parent {
            Some(p) => {
                let p_rendered = nearest_rendered
                    .get(p.as_str())
                    .copied()
                    .unwrap_or(p.as_str());
                if p_rendered == e.id.as_str() {
                    roots.push(e);
                } else {
                    children_of.entry(p_rendered).or_default().push(e);
                }
            }
            None => roots.push(e),
        }
    }

    // Hoist entities whose parent isn't rendered.
    for e in &kg.entities {
        if !render_set.contains(e.kind.as_str()) {
            continue;
        }
        if let Some(p) = &e.parent {
            let pr = nearest_rendered.get(p.as_str()).copied();
            if pr.is_none() {
                roots.push(e);
            }
        }
    }

    // Build qualified id paths.
    let mut qualified: HashMap<&str, String> = HashMap::new();
    for e in &kg.entities {
        if !render_set.contains(e.kind.as_str()) {
            continue;
        }
        let mut parts: Vec<String> = vec![sanitize_id(&e.id)];
        let mut cur_parent = e.parent.as_deref();
        while let Some(p) = cur_parent {
            let pr = nearest_rendered.get(p).copied().unwrap_or(p);
            if let Some(pe) = by_id.get(pr) {
                if render_set.contains(pe.kind.as_str()) {
                    parts.push(sanitize_id(pr));
                    cur_parent = pe.parent.as_deref();
                    continue;
                }
            }
            break;
        }
        parts.reverse();
        qualified.insert(e.id.as_str(), parts.join("."));
    }

    RenderTree {
        by_id,
        nearest_rendered,
        children_of,
        roots,
        qualified,
        render_set,
    }
}

/// Iterate the cross-edges (`refers_to`, `follows`, `cites`) the way both
/// renderers want them: with the same direction-flipping for `follows`,
/// the same sibling-only filter for `follows`, and the same nearest-ancestor
/// remapping for `refers_to` / `cites`. Yields (from_id, to_id, kind_str)
/// tuples already deduplicated.
pub(in crate::kg) fn cross_edges<'a>(
    kg: &'a KnowledgeGraph,
    rt: &'a RenderTree<'a>,
    follows: bool,
    refers_to: bool,
    cites: bool,
) -> Vec<(&'a str, &'a str, &'static str)> {
    let mut out = Vec::new();
    let mut emitted: HashSet<(&str, &str, &'static str)> = HashSet::new();

    for r in &kg.relations {
        let kind = match r.kind.as_str() {
            "refers_to" if refers_to => "refers_to",
            "follows" if follows => "follows",
            "cites" if cites => "cites",
            _ => continue,
        };

        let (from_id, to_id) = if kind == "follows" {
            (r.to.as_str(), r.from.as_str())
        } else {
            (r.from.as_str(), r.to.as_str())
        };

        let (from, to) = if kind == "follows" {
            let from_e = match rt.by_id.get(from_id) {
                Some(e) if rt.render_set.contains(e.kind.as_str()) => e,
                _ => continue,
            };
            let to_e = match rt.by_id.get(to_id) {
                Some(e) if rt.render_set.contains(e.kind.as_str()) => e,
                _ => continue,
            };
            if from_e.parent != to_e.parent {
                continue;
            }
            (from_id, to_id)
        } else {
            let from = rt.nearest_rendered.get(from_id).copied().unwrap_or(from_id);
            let to = rt.nearest_rendered.get(to_id).copied().unwrap_or(to_id);
            (from, to)
        };

        if from == to {
            continue;
        }
        if !emitted.insert((from, to, kind)) {
            continue;
        }
        out.push((from, to, kind));
    }
    out
}

// Options shared by D2 and dot renderers ---------------------------------

#[derive(Debug, Clone)]
pub struct D2Options {
    /// Only render entities whose kind is in this set as boxes/containers.
    /// The rest contribute to aggregated cross-reference arrows but don't get
    /// their own node.  Default: section + environment + document.
    pub render_kinds: Vec<String>,
    /// Include `follows` arrows (dashed).  Off by default — they clutter.
    pub follows: bool,
    /// Include `refers_to` arrows (solid).  On by default.
    pub refers_to: bool,
    /// Include `cites` arrows.  Off by default.
    pub cites: bool,
    /// Truncate titles to this many chars.
    pub title_chars: usize,
}

impl Default for D2Options {
    fn default() -> Self {
        Self {
            render_kinds: vec!["document".into(), "section".into(), "environment".into()],
            follows: false,
            refers_to: true,
            cites: false,
            title_chars: 60,
        }
    }
}
