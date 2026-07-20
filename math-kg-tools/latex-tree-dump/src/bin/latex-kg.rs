use std::fs;
use std::io::{self, Read};
use std::process::ExitCode;

use clap::{ArgAction, Parser};
use latex_tree_dump::counters::calculate_element_numbers;
use latex_tree_dump::kg::{
    self, BuildOptions, Builder, D2Options, IdGenerator, KnowledgeGraph, SequentialIdGen,
};
use latex_tree_dump::semantic::SemNode;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Json,
    D2,
    Dot,
}

#[derive(Parser, Debug)]
#[command(name = "latex-kg")]
#[command(about = "Build a knowledge graph from the semantic JSON produced by latex-tree-dump", long_about = None)]
#[command(after_help = "\
If FILE is omitted or '-', reads from stdin.\n\
\n\
Output modes are mutually exclusive; default is --json.\n\
Render with:\n\
  d2 --layout=elk in.d2 out.svg\n\
  dot -Tsvg in.dot -o out.svg\n\
")]
struct Cli {
    /// Input semantic JSON file. STDIN if omitted or '-'.
    #[arg(value_name = "FILE")]
    path: Option<String>,

    /// Output as pretty-printed KG JSON (default).
    #[arg(long, action = ArgAction::SetTrue, group = "output")]
    json: bool,

    /// Output as D2 source.
    #[arg(long, action = ArgAction::SetTrue, group = "output")]
    d2: bool,

    /// Output as Graphviz dot source.
    #[arg(long, action = ArgAction::SetTrue, group = "output")]
    dot: bool,

    /// Surface inline \commands (\emph, \textbf, ...) as entities.
    #[arg(long)]
    inline_commands: bool,

    /// Suppress 'cites' relations to external bib keys.
    #[arg(long = "no-cites", action = ArgAction::SetFalse, default_value_t = true)]
    build_cites: bool,

    /// Render every entity, not just sections + environments.
    #[arg(long, alias = "d2-full")]
    full: bool,

    /// Include 'follows' arrows (dashed).
    #[arg(long = "show-follows", alias = "d2-follows")]
    follows: bool,

    /// Suppress 'refers_to' arrows.
    #[arg(long = "no-refs", alias = "d2-no-refs", action = ArgAction::SetFalse, default_value_t = true)]
    refers_to: bool,

    /// Include 'cites' arrows.
    #[arg(long = "show-cites", alias = "d2-cites")]
    show_cites: bool,

    /// Truncate titles in node labels to N characters.
    #[arg(
        long = "title-chars",
        alias = "d2-title-chars",
        default_value_t = 60,
        value_name = "N"
    )]
    title_chars: usize,

    /// "Root" TeX file that should be treated as the main .tex file
    /// that is used to build a multifile project. This is required to
    /// try to resolve include order to compute numbering of chapters,
    /// sections, etc.
    #[arg(long = "project-root-file", alias = "rootfile")]
    root_file: Option<String>,
}

fn read_input(path: Option<&str>) -> io::Result<String> {
    match path {
        None | Some("-") => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            Ok(buf)
        }
        Some(p) => fs::read_to_string(p),
    }
}

fn install_broken_pipe_handler() {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let msg = info
            .payload()
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| info.payload().downcast_ref::<String>().map(|s| s.as_str()))
            .unwrap_or("");
        if msg.contains("Broken pipe") {
            std::process::exit(0);
        }
        default_hook(info);
    }));
}

fn ns_from_hash(hash: &str) -> Option<String> {
    const N: usize = 12;
    if hash.len() < N {
        None
    } else {
        Some(hash[..N].to_string())
    }
}

#[derive(Debug)]
struct LabelSite {
    ns: String,
    start: (usize, usize),
    end: (usize, usize),
}

fn collect_label_defs(
    node: &SemNode,
    ns: &str,
    out: &mut std::collections::HashMap<String, Vec<LabelSite>>,
) {
    if node.kind == "file" {
        let next_ns = node.lookup_attribute("ns").unwrap_or(ns.to_string());
        for c in &node.children {
            collect_label_defs(c, &next_ns, out);
        }
        return;
    }
    if node.kind == "label_def" {
        if let Some(name) = node.lookup_attribute("name") {
            out.entry(name.to_string()).or_default().push(LabelSite {
                ns: ns.to_string(),
                start: node.start,
                end: node.end,
            });
        }
    }
    for c in &node.children {
        collect_label_defs(c, ns, out);
    }
}

fn main() -> ExitCode {
    install_broken_pipe_handler();

    let cli = Cli::parse();

    let mode = if cli.d2 {
        Mode::D2
    } else if cli.dot {
        Mode::Dot
    } else {
        // default is json (also covers explicit --json)
        Mode::Json
    };

    let build = BuildOptions {
        inline_commands: cli.inline_commands,
        cites: cli.build_cites,
    };

    let mut d2 = D2Options::default();
    d2.follows = cli.follows;
    d2.refers_to = cli.refers_to;
    d2.cites = cli.show_cites;
    d2.title_chars = cli.title_chars;
    if cli.full {
        // include every entity kind we produce.
        d2.render_kinds = vec![
            "document",
            "section",
            "environment",
            "inline_math",
            "display_math",
            "label_def",
            "label_ref",
            "citation",
            "declaration",
            "command",
        ]
        .into_iter()
        .map(String::from)
        .collect();
    }

    let raw = match read_input(cli.path.as_deref()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read input: {e}");
            return ExitCode::FAILURE;
        }
    };

    let mut root: SemNode = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: failed to parse semantic JSON: {e}");
            return ExitCode::FAILURE;
        }
    };

    // If a "rootfile" was provided that includes all of the other .tex files
    // for a document, use that to calculate what we expect the numbers to
    // be for different document elements associated with TeX counters.
    if let Some(rootfile) = cli.root_file {
        calculate_element_numbers(&mut root, &rootfile);
    }

    let base_ns = root
        .provenance
        .as_ref()
        .and_then(|p| ns_from_hash(&p.hash))
        .unwrap_or_default();

    // Duplicate labels are ambiguous in a multi-file corpus: error out.
    let mut labels: std::collections::HashMap<String, Vec<LabelSite>> =
        std::collections::HashMap::new();
    collect_label_defs(&root, &base_ns, &mut labels);
    let mut dupes: Vec<(String, Vec<LabelSite>)> =
        labels.into_iter().filter(|(_, v)| v.len() > 1).collect();
    if !dupes.is_empty() {
        dupes.sort_by(|a, b| a.0.cmp(&b.0));
        eprintln!("error: duplicate label definitions found:");
        for (label, sites) in dupes {
            eprintln!("  {label}");
            for s in sites {
                eprintln!(
                    "    ns={} @{}:{}-{}:{}",
                    s.ns,
                    s.start.0 + 1,
                    s.start.1,
                    s.end.0 + 1,
                    s.end.1
                );
            }
        }
        return ExitCode::from(1);
    }

    let mut ids = SequentialIdGen::new();
    ids.set_namespace(&base_ns);
    let kg: KnowledgeGraph = Builder::new(build, &mut ids)
        .with_namespace(base_ns)
        .build(&root);

    match mode {
        Mode::Json => match serde_json::to_string_pretty(&kg) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("error: failed to serialize KG: {e}");
                return ExitCode::FAILURE;
            }
        },
        Mode::D2 => {
            print!("{}", kg::render_d2(&kg, &d2));
        }
        Mode::Dot => {
            print!("{}", kg::render_dot(&kg, &d2));
        }
    }

    ExitCode::SUCCESS
}
