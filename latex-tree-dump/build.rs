use std::path::PathBuf;

fn main() {
    let src_dir: PathBuf = ["grammar", "src"].iter().collect();

    let mut build = cc::Build::new();
    build.include(&src_dir);
    build.file(src_dir.join("parser.c"));
    build.file(src_dir.join("scanner.c"));

    // Silence the loud warnings the generated parser produces.
    build.flag_if_supported("-Wno-unused-parameter");
    build.flag_if_supported("-Wno-unused-but-set-variable");
    build.flag_if_supported("-Wno-trigraphs");
    build.flag_if_supported("-Wno-implicit-fallthrough");

    build.compile("tree-sitter-latex");

    println!("cargo:rerun-if-changed=grammar/src/parser.c");
    println!("cargo:rerun-if-changed=grammar/src/scanner.c");
    println!("cargo:rerun-if-changed=grammar/src/tree_sitter/parser.h");
    println!("cargo:rerun-if-changed=grammar/src/tree_sitter/alloc.h");
    println!("cargo:rerun-if-changed=grammar/src/tree_sitter/array.h");
}
