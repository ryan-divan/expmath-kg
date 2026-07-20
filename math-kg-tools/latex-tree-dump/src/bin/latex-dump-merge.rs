use clap::Parser;

use sha2::{Digest, Sha256};
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

use std::collections::HashSet;
use std::fs;
use std::process::ExitCode;

use latex_tree_dump::semantic::{Provenance, SemNode, ToolInfo};

#[derive(Parser, Debug)]
#[command(name = "latex-dump-merge")]
#[command(about = "Merge latex-tree-dump semantic-json outputs into one document", long_about = None)]
struct Args {
    /// Existing merged JSON to extend (incremental mode).
    #[arg(long, value_name = "FILE")]
    base: Option<String>,

    /// Output path. STDOUT if omitted.
    #[arg(short, long, value_name = "FILE")]
    output: Option<String>,

    /// Input semantic-json files to merge, in the intended LaTeX processing order.
    #[arg(value_name = "FILE", required = true)]
    inputs: Vec<String>,
}

fn ns_from_hash(hash: &str) -> Result<String, String> {
    const N: usize = 12;
    if hash.len() < N {
        return Err(format!("hash too short for namespace: {hash}"));
    }
    Ok(hash[..N].to_string())
}

fn read_json(path: &str) -> Result<SemNode, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("{path}: failed to read: {e}"))?;
    serde_json::from_str(&raw).map_err(|e| format!("{path}: failed to parse JSON: {e}"))
}

fn write_json(path: Option<&str>, root: &SemNode) -> Result<(), String> {
    let out =
        serde_json::to_string(root).map_err(|e| format!("failed to serialize merged JSON: {e}"))?;
    match path {
        None | Some("-") => {
            print!("{out}");
            Ok(())
        }
        Some(p) => fs::write(p, out).map_err(|e| format!("{p}: failed to write: {e}")),
    }
}

fn bundle_hash(input_tool: (&str, &str), inputs: &[Provenance]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"latex-dump-merge\n");
    hasher.update(input_tool.0.as_bytes());
    hasher.update(b"\n");
    hasher.update(input_tool.1.as_bytes());
    hasher.update(b"\n");
    for p in inputs {
        hasher.update(p.hash.as_bytes());
        hasher.update(b"\n");
    }
    hex::encode(hasher.finalize())
}

fn main() -> ExitCode {
    let args = Args::parse();

    let mut merged_children: Vec<SemNode> = Vec::new();
    let mut merged_inputs: Vec<Provenance> = Vec::new();
    let mut seen_hashes: HashSet<String> = HashSet::new();
    let mut expected_tool: Option<(String, String)> = None;

    if let Some(base) = args.base.as_deref() {
        let mut root = match read_json(base) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
        };

        if root.kind != "document" {
            eprintln!(
                "error: {base}: expected root kind=\"document\", got kind=\"{}\"",
                root.kind
            );
            return ExitCode::from(2);
        }

        let prov = match root.provenance.take() {
            Some(p) => p,
            None => {
                eprintln!("error: {base}: missing provenance on root");
                return ExitCode::from(2);
            }
        };
        let inputs = match prov.inputs {
            Some(v) => v,
            None => {
                eprintln!("error: {base}: missing provenance.inputs on root");
                return ExitCode::from(2);
            }
        };

        for mut p in inputs {
            if p.hash_algo != "sha256" {
                eprintln!("error: {base}: unsupported hash algorithm: {}", p.hash_algo);
                return ExitCode::from(2);
            }
            if expected_tool.is_none() {
                expected_tool = Some((p.tool.name.clone(), p.tool.version.clone()));
            } else if expected_tool.as_ref().unwrap()
                != &(p.tool.name.clone(), p.tool.version.clone())
            {
                eprintln!(
                    "error: {base}: mixed tool versions in provenance.inputs: {} {} vs {} {}",
                    expected_tool.as_ref().unwrap().0,
                    expected_tool.as_ref().unwrap().1,
                    p.tool.name,
                    p.tool.version,
                );
                return ExitCode::from(2);
            }
            if !seen_hashes.insert(p.hash.clone()) {
                eprintln!(
                    "error: {base}: duplicate hash in provenance.inputs: {}",
                    p.hash
                );
                return ExitCode::from(2);
            }
            if p.ns.is_none() {
                match ns_from_hash(&p.hash) {
                    Ok(ns) => p.ns = Some(ns),
                    Err(e) => {
                        eprintln!("error: {base}: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            merged_inputs.push(p);
        }

        if root.children.iter().any(|c| c.kind != "file") {
            eprintln!("error: {base}: expected merged JSON with only file wrapper children");
            return ExitCode::from(2);
        }
        if root.children.len() != merged_inputs.len() {
            eprintln!(
                "error: {base}: inconsistent merge: {} file children but {} provenance.inputs",
                root.children.len(),
                merged_inputs.len(),
            );
            return ExitCode::from(2);
        }

        merged_children.append(&mut root.children);
    }

    for path in &args.inputs {
        let doc = match read_json(path) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
        };
        if doc.kind != "document" {
            eprintln!(
                "error: {path}: expected root kind=\"document\", got kind=\"{}\"",
                doc.kind
            );
            return ExitCode::from(2);
        }
        let mut p = match doc.provenance {
            Some(p) => p,
            None => {
                eprintln!("error: {path}: missing provenance on root");
                return ExitCode::from(2);
            }
        };
        if p.hash_algo != "sha256" {
            eprintln!("error: {path}: unsupported hash algorithm: {}", p.hash_algo);
            return ExitCode::from(2);
        }
        if p.inputs.is_some() {
            eprintln!("error: {path}: expected file semantic-json (no provenance.inputs), got merged JSON");
            return ExitCode::from(2);
        }

        if expected_tool.is_none() {
            expected_tool = Some((p.tool.name.clone(), p.tool.version.clone()));
        } else if expected_tool.as_ref().unwrap() != &(p.tool.name.clone(), p.tool.version.clone())
        {
            eprintln!(
                "error: {path}: tool mismatch: expected {} {}, got {} {}",
                expected_tool.as_ref().unwrap().0,
                expected_tool.as_ref().unwrap().1,
                p.tool.name,
                p.tool.version,
            );
            return ExitCode::from(2);
        }

        if !seen_hashes.insert(p.hash.clone()) {
            eprintln!("error: {path}: duplicate input content hash: {}", p.hash);
            return ExitCode::from(2);
        }

        let ns = match ns_from_hash(&p.hash) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("error: {path}: {e}");
                return ExitCode::from(2);
            }
        };
        p.ns = Some(ns.clone());

        // Strip the per-file document wrapper and store its children under a
        // non-entity file container.
        let mut file = SemNode {
            kind: "file".to_string(),
            provenance: None,
            attrs: vec![
                ("ns".to_string(), ns),
                ("hash".to_string(), p.hash.clone()),
                ("input".to_string(), p.input.clone()),
                ("filename".to_string(), p.filename.clone()),
            ],
            start: (0, 0),
            end: (0, 0),
            children: doc.children,
            computed_number: doc.computed_number,
        };
        // Ensure stable ordering of attrs for readability.
        file.attrs.sort_by(|a, b| a.0.cmp(&b.0));

        merged_inputs.push(p);
        merged_children.push(file);
    }

    let expected_tool = match expected_tool {
        Some(t) => t,
        None => {
            eprintln!("error: no inputs provided");
            return ExitCode::from(2);
        }
    };

    let read_at = OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .expect("failed to format timestamp");
    let hash = bundle_hash((&expected_tool.0, &expected_tool.1), &merged_inputs);

    let mut out = SemNode {
        kind: "document".to_string(),
        provenance: Some(Provenance {
            input: "(merged)".to_string(),
            filename: "(merged)".to_string(),
            hash,
            hash_algo: "sha256".to_string(),
            read_at,
            tool: ToolInfo {
                name: env!("CARGO_BIN_NAME").to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
            },
            ns: None,
            inputs: Some(merged_inputs),
        }),
        attrs: Vec::new(),
        start: (0, 0),
        end: (0, 0),
        children: merged_children,
        computed_number: None,
    };

    // Order provenance inputs by the merge order (already), but build a mapping
    // from ns -> provenance entry uniqueness at write time.
    if let Some(p) = out.provenance.as_mut() {
        if let Some(inputs) = p.inputs.as_mut() {
            let mut seen_ns: HashSet<String> = HashSet::new();
            for inp in inputs.iter() {
                if let Some(ns) = inp.ns.as_deref() {
                    if !seen_ns.insert(ns.to_string()) {
                        eprintln!("error: namespace collision: {ns}");
                        return ExitCode::from(2);
                    }
                }
            }
        }
    }

    if let Err(e) = write_json(args.output.as_deref(), &out) {
        eprintln!("error: {e}");
        return ExitCode::from(2);
    }

    ExitCode::SUCCESS
}
