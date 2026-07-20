"""
Pre-processes LaTeX source files with latexpp (https://github.com/phfaist/latexpp)
before they reach latex-tree-dump: resolves \\input/\\include directives and
expands \\newcommand/\\newenvironment-defined macros, using the fix pipeline
declared in lppconfig.yml (in that order -- see the comments there).

Usage:
    python preprocess.py --outdir <output_dir> <tex_paths>
"""

import os
import re
import argparse
import contextlib
import tempfile
from pathlib import Path

import yaml

from latexpp.preprocessor import LatexPreprocessor

MODULE_DIR = Path(__file__).resolve().parent
LPPCONFIG_PATH = MODULE_DIR / "lppconfig.yml"


def load_lppconfig(lppconfig_path=LPPCONFIG_PATH):
    with open(lppconfig_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_lppconfig_output_dir(output_dir, lppconfig_path=LPPCONFIG_PATH):
    """
    Updates the `output_dir:` line in lppconfig.yml in place so the config
    file on disk reflects where preprocessing output was last written,
    without disturbing the rest of the file (comments, fix list, etc.) the
    way a full YAML round-trip through PyYAML's dumper would.
    """
    text = lppconfig_path.read_text(encoding="utf-8")
    # yaml.safe_dump() emits a trailing "...\n" document-end marker after a
    # bare scalar; keep only the scalar line itself.
    quoted = yaml.safe_dump(str(output_dir)).split("\n")[0]

    new_text, n = re.subn(r"(?m)^output_dir:.*$", f"output_dir: {quoted}", text, count=1)
    if n == 0:
        raise ValueError(f"Could not find an 'output_dir:' key in {lppconfig_path}")

    lppconfig_path.write_text(new_text, encoding="utf-8")


@contextlib.contextmanager
def chdir(path):
    prev = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def _run_fix_stage(fix, src_fname, src_dir, dest_dir, out_name, *, omit_processed_by):
    pp = LatexPreprocessor(
        output_dir=str(dest_dir),
        main_doc_fname=str(src_fname),
        main_doc_output_fname=out_name,
        config_dir=str(src_dir),
    )
    pp.install_fixes_from_config([fix])
    pp.omit_processed_by = omit_processed_by

    # latexpp's EvalInput fix resolves \input/\include paths relative to the
    # process's current working directory, not to config_dir (this is a
    # latexpp limitation, not a choice made here). Run from the file's own
    # directory so relative \input paths in the document resolve correctly.
    with chdir(src_dir):
        pp.initialize()
        pp.execute_main()
        pp.finalize()


def preprocess_file(tex_path, output_dir, fixes):
    """
    Runs the latexpp fixes on a single LaTeX file, one fix at a time, and
    returns the path to the preprocessed output (same basename as the input
    file).

    Each fix runs as its own separate pass over a freshly re-parsed file
    (rather than chaining all fixes within a single LatexPreprocessor/parse),
    because latexpp's custom-macro recognition is tied to the parsing state
    at the moment a file is parsed: EvalInput parses each \\input-ed file
    with a brand new parsing state that never saw the \\newcommand
    definitions from the including file, so a later fix in the same parse
    can't tell that a macro used inside an \\input-ed file was custom-defined
    upstream, and leaves it unexpanded. Re-parsing the fully flattened output
    from scratch for the next fix avoids that isolation entirely.
    """
    tex_path = Path(tex_path).resolve()

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="latexpp_stage_") as tmp_root:
        current_fname = tex_path
        current_dir = tex_path.parent

        for i, fix in enumerate(fixes):
            is_last = i == len(fixes) - 1
            stage_dir = output_dir if is_last else Path(tmp_root) / f"stage{i}"
            stage_dir.mkdir(parents=True, exist_ok=True)

            _run_fix_stage(
                fix, current_fname, current_dir, stage_dir, tex_path.name,
                omit_processed_by=not is_last,
            )

            current_fname = stage_dir / tex_path.name
            current_dir = stage_dir

    return output_dir / tex_path.name


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess LaTeX files with latexpp: resolve \\input/\\include, "
                    "then expand \\newcommand/\\newenvironment macros."
    )
    parser.add_argument("tex_paths", nargs="+", help="LaTeX file(s) to preprocess")
    parser.add_argument("-o", "--outdir", required=True,
                        help="Directory to write preprocessed output into")
    args = parser.parse_args()

    # Keep lppconfig.yml's output_dir in sync with where we're actually
    # writing output, so the config file on disk reflects the last run.
    set_lppconfig_output_dir(args.outdir)
    fixes = load_lppconfig()["fixes"]

    outdir = Path(args.outdir)
    for tex_path in args.tex_paths:
        tex_path = Path(tex_path)
        out_path = preprocess_file(tex_path, outdir / tex_path.stem, fixes)
        print(f"Preprocessed {tex_path} -> {out_path}")


if __name__ == "__main__":
    main()
