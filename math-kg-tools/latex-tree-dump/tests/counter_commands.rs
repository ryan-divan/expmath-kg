use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use latex_tree_dump::kg::KnowledgeGraph;
use latex_tree_dump::semantic::SemNode;

fn run_command(bin: &str, args: &[&str], cwd: Option<&Path>, stdin: Option<&str>) -> String {
    let mut command = Command::new(bin);
    command
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(dir) = cwd {
        command.current_dir(dir);
    }
    if stdin.is_some() {
        command.stdin(Stdio::piped());
    }

    let mut child = command.spawn().expect("failed to spawn command");
    if let Some(input) = stdin {
        child
            .stdin
            .as_mut()
            .expect("stdin was not piped")
            .write_all(input.as_bytes())
            .expect("failed to write stdin");
    }

    let output = child
        .wait_with_output()
        .expect("failed to wait for command");
    assert!(
        output.status.success(),
        "command failed: {} {:?}\nstdout:\n{}\nstderr:\n{}",
        bin,
        args,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("command stdout was not utf-8")
}

fn test_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests")
}

fn fixture_path(name: &str) -> PathBuf {
    test_dir().join(name)
}

fn temp_workspace() -> PathBuf {
    let unique = format!(
        "latex-tree-dump-tests-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock went backwards")
            .as_nanos()
    );
    let dir = std::env::temp_dir().join(unique);
    fs::create_dir_all(&dir).expect("failed to create temp dir");
    dir
}

fn lookup_attr(node: &SemNode, attr: &str) -> Option<String> {
    node.lookup_attribute(attr)
}

#[test]
fn counter_commands_are_normalized_in_semantic_json() {
    let input = fixture_path("counters.tex");
    let semantic_json = run_command(
        env!("CARGO_BIN_EXE_latex-tree-dump"),
        &[
            "--input",
            input.to_str().unwrap(),
            "--mode",
            "semantic-json",
        ],
        Some(Path::new(env!("CARGO_MANIFEST_DIR"))),
        None,
    );
    let root: SemNode =
        serde_json::from_str(&semantic_json).expect("failed to parse semantic json");

    let document_env = root
        .children
        .iter()
        .find(|node| {
            node.kind == "environment" && lookup_attr(node, "name").as_deref() == Some("document")
        })
        .expect("missing document environment");

    let setcounter = &document_env.children[0];
    assert_eq!(setcounter.kind, "command");
    assert_eq!(
        lookup_attr(setcounter, "name").as_deref(),
        Some("setcounter")
    );
    assert_eq!(
        lookup_attr(setcounter, "counter").as_deref(),
        Some("section")
    );
    assert_eq!(lookup_attr(setcounter, "value").as_deref(), Some("42"));
    assert!(setcounter.children.is_empty());

    let first_section = document_env
        .children
        .iter()
        .find(|node| {
            node.kind == "section" && lookup_attr(node, "title").as_deref() == Some("Test")
        })
        .expect("missing first section");
    assert_eq!(
        lookup_attr(first_section, "name").as_deref(),
        Some("section")
    );
    let command_names: Vec<String> = first_section
        .children
        .iter()
        .filter(|node| node.kind == "command")
        .map(|node| lookup_attr(node, "name").expect("missing command name"))
        .collect();

    assert_eq!(
        command_names,
        vec!["newcounter", "addtocounter", "stepcounter"]
    );
    assert_eq!(
        lookup_attr(&first_section.children[0], "counter").as_deref(),
        Some("myfancycounter")
    );
    assert_eq!(
        lookup_attr(&first_section.children[0], "supercounter").as_deref(),
        Some("section")
    );
    assert_eq!(
        lookup_attr(&first_section.children[1], "value").as_deref(),
        Some("42")
    );
    assert_eq!(
        lookup_attr(&first_section.children[2], "counter").as_deref(),
        Some("section")
    );
}

#[test]
fn counter_mutations_drive_section_numbers() {
    let input = fixture_path("counters.tex");
    let semantic_json = run_command(
        env!("CARGO_BIN_EXE_latex-tree-dump"),
        &[
            "--input",
            input.to_str().unwrap(),
            "--mode",
            "semantic-json",
        ],
        Some(Path::new(env!("CARGO_MANIFEST_DIR"))),
        None,
    );
    let kg_json = run_command(
        env!("CARGO_BIN_EXE_latex-kg"),
        &["--project-root-file", "counters.tex", "--json"],
        Some(Path::new(env!("CARGO_MANIFEST_DIR"))),
        Some(&semantic_json),
    );
    let kg: KnowledgeGraph = serde_json::from_str(&kg_json).expect("failed to parse kg json");

    let first = kg
        .entities
        .iter()
        .find(|entity| entity.kind == "section" && entity.title.as_deref() == Some("Test"))
        .expect("missing first section entity");
    let second = kg
        .entities
        .iter()
        .find(|entity| entity.kind == "section" && entity.title.as_deref() == Some("Test 2"))
        .expect("missing second section entity");

    assert_eq!(first.computed_number.as_deref(), Some("43"));
    assert_eq!(second.computed_number.as_deref(), Some("45"));
    assert_eq!(first.subkind.as_deref(), Some("section"));
    assert_eq!(second.subkind.as_deref(), Some("section"));
    assert!(
        first.content.is_none(),
        "counter commands should not leak into section content"
    );
}

#[test]
fn include_order_follows_latex_document_order() {
    let workspace = temp_workspace();
    let result = (|| {
        fs::write(
            workspace.join("root.tex"),
            "\\documentclass{article}\n\\begin{document}\n\\input{a}\n\\input{c}\n\\end{document}\n",
        )
        .expect("failed to write root.tex");
        fs::write(workspace.join("a.tex"), "\\section{A}\n\\input{b}\n")
            .expect("failed to write a.tex");
        fs::write(workspace.join("b.tex"), "\\stepcounter{section}\n")
            .expect("failed to write b.tex");
        fs::write(workspace.join("c.tex"), "\\section{C}\n").expect("failed to write c.tex");

        for name in ["root", "a", "b", "c"] {
            let tex_path = workspace.join(format!("{name}.tex"));
            let json = run_command(
                env!("CARGO_BIN_EXE_latex-tree-dump"),
                &[
                    "--input",
                    tex_path.to_str().unwrap(),
                    "--mode",
                    "semantic-json",
                ],
                Some(Path::new(env!("CARGO_MANIFEST_DIR"))),
                None,
            );
            fs::write(workspace.join(format!("{name}.json")), json)
                .expect("failed to write semantic json");
        }

        let merged_json = run_command(
            env!("CARGO_BIN_EXE_latex-dump-merge"),
            &[
                workspace.join("root.json").to_str().unwrap(),
                workspace.join("a.json").to_str().unwrap(),
                workspace.join("b.json").to_str().unwrap(),
                workspace.join("c.json").to_str().unwrap(),
            ],
            Some(Path::new(env!("CARGO_MANIFEST_DIR"))),
            None,
        );
        let kg_json = run_command(
            env!("CARGO_BIN_EXE_latex-kg"),
            &["--project-root-file", "root.tex", "--json"],
            Some(Path::new(env!("CARGO_MANIFEST_DIR"))),
            Some(&merged_json),
        );
        let kg: KnowledgeGraph =
            serde_json::from_str(&kg_json).expect("failed to parse merged kg json");

        let a = kg
            .entities
            .iter()
            .find(|entity| entity.kind == "section" && entity.title.as_deref() == Some("A"))
            .expect("missing section A");
        let c = kg
            .entities
            .iter()
            .find(|entity| entity.kind == "section" && entity.title.as_deref() == Some("C"))
            .expect("missing section C");

        assert_eq!(a.computed_number.as_deref(), Some("1"));
        assert_eq!(c.computed_number.as_deref(), Some("3"));
    })();

    fs::remove_dir_all(&workspace).expect("failed to remove temp dir");
    result
}
