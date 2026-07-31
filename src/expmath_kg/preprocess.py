"""
Pre-processes LaTeX source files with latexpp (https://github.com/phfaist/latexpp)
before they reach latex-tree-dump: resolves \\input/\\include directives and
expands \\newcommand/\\newenvironment-defined macros, using the fix pipeline
declared in lppconfig.yml (in that order -- see the comments there).

latex-tree-dump parses exactly one file and does not follow \\input or expand
macros, so without this step a project split across files dumps as little more
than its root wrapper. This module is what scripts/latex/*_from_src.py run
before dumping; scripts/preprocess/preprocess.py is a CLI over the same code
for preprocessing without building a KG.
"""

import os
import contextlib
import tempfile
from pathlib import Path

import yaml

MODULE_DIR = Path(__file__).resolve().parent
LPPCONFIG_PATH = MODULE_DIR / "lppconfig.yml"

# Directory name preprocessed output is written into, under the project root.
OUTPUT_SUBDIR = "cleantex"

# Directory whose immediate children are treated as project roots by
# default_output_dir(); see there.
PROJECTS_DIR_NAME = "projects"


class PreprocessError(Exception):
    """A LaTeX file could not be preprocessed."""


def load_fixes(lppconfig_path=LPPCONFIG_PATH):
    """Returns the ordered list of latexpp fix names to apply."""
    with open(lppconfig_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    fixes = config.get("fixes")
    if not fixes:
        raise PreprocessError(f"No 'fixes' list found in {lppconfig_path}")

    return fixes


def default_output_dir(tex_path):
    """
    Returns the directory preprocessed output for `tex_path` goes into when
    the caller doesn't name one: <project root>/cleantex, where the project
    root is the ancestor of `tex_path` that sits directly inside a directory
    named `projects` (so projects/carleson-master/blueprint/src/print.tex ->
    projects/carleson-master/cleantex).

    Keeping one cleantex/ per project rather than one per source directory
    matches where these files already live by hand, and keeps the flattened
    document next to the project it came from -- which matters because the
    preprocessed file is what latex-tree-dump measures its line/column spans
    against, so it stays the only file those spans (and the `input` path
    recorded in Neo4j provenance) can be read against later.

    For a .tex outside any `projects` directory there is no project root to
    find, so output lands in a cleantex/ beside the file itself.
    """
    tex_path = Path(tex_path).resolve()

    for ancestor in tex_path.parents:
        if ancestor.parent.name == PROJECTS_DIR_NAME:
            return ancestor / OUTPUT_SUBDIR

    return tex_path.parent / OUTPUT_SUBDIR


@contextlib.contextmanager
def chdir(path):
    prev = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def _run_fix_stage(fix, src_fname, src_dir, dest_dir, out_name):
    # Imported lazily so that only the code paths that actually preprocess
    # require latexpp to be installed -- `--no-preprocess` still works on an
    # interpreter without it, and the default path fails with the message
    # below instead of an ImportError at script-import time.
    try:
        from latexpp.preprocessor import LatexPreprocessor
    except ImportError as e:
        raise PreprocessError(
            "latexpp is not installed, so LaTeX files cannot be preprocessed. "
            "Install it with `pip install -r requirements.txt`, or re-run with "
            "--no-preprocess to use the LaTeX sources as-is."
        ) from e

    pp = LatexPreprocessor(
        output_dir=str(dest_dir),
        main_doc_fname=str(src_fname),
        main_doc_output_fname=out_name,
        config_dir=str(src_dir),
    )
    pp.install_fixes_from_config([fix])

    # Suppress latexpp's "Automatically processed by latexpp ... on <date>"
    # banner. It carries a wall-clock timestamp, which would make every run
    # produce different bytes for an unchanged document -- and latex-kg
    # namespaces entity IDs by the sha256 of the file it dumped
    # ("e141aadde476:E00001"), so re-importing an unchanged project would
    # MERGE a whole duplicate node set into Neo4j instead of updating it in
    # place. Suppressing it unconditionally also means a hand-run of the CLI
    # and a pipeline run produce byte-identical output.
    pp.omit_processed_by = True

    # latexpp's EvalInput fix resolves \input/\include paths relative to the
    # process's current working directory, not to config_dir (this is a
    # latexpp limitation, not a choice made here). Run from the file's own
    # directory so relative \input paths in the document resolve correctly.
    with chdir(src_dir):
        pp.initialize()
        pp.execute_main()
        pp.finalize()


def preprocess_file(tex_path, output_dir, fixes=None):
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

    Raises PreprocessError if latexpp cannot parse the document.
    """
    tex_path = Path(tex_path).resolve()

    if fixes is None:
        fixes = load_fixes()

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="latexpp_stage_") as tmp_root:
        current_fname = tex_path
        current_dir = tex_path.parent

        for i, fix in enumerate(fixes):
            is_last = i == len(fixes) - 1
            stage_dir = output_dir if is_last else Path(tmp_root) / f"stage{i}"
            stage_dir.mkdir(parents=True, exist_ok=True)

            try:
                _run_fix_stage(fix, current_fname, current_dir, stage_dir, tex_path.name)
            except PreprocessError:
                raise
            except Exception as e:
                # latexpp/pylatexenc raise deep parser exceptions whose
                # tracebacks run to hundreds of frames. The message itself is
                # usually specific ("Unexpected closing environment ... @
                # (line 203, col 0)"), so surface that against the file it
                # came from and drop the rest.
                raise PreprocessError(
                    f"{tex_path}: latexpp fix '{fix}' failed: {e}"
                ) from e

            current_fname = stage_dir / tex_path.name
            current_dir = stage_dir

    return output_dir / tex_path.name


def preprocess_paths(tex_paths, output_dir=None, fixes=None):
    """
    Preprocesses each path in `tex_paths` and returns the preprocessed paths
    in the same order -- the entry point the KG pipelines use.

    Order is preserved because latex-dump-merge takes the files in the order
    given and carries TeX counters across them, and because the caller pairs
    each tex path with its provenance positionally.

    `output_dir` overrides default_output_dir() for every file; pass a
    throwaway directory to avoid writing next to the sources.
    """
    # Resolved up front so the destinations computed below are the ones
    # preprocess_file will actually write: it resolves its argument too, and
    # names the output after the resolved file. Comparing unresolved names
    # here would let a symlink pointing at a differently-named file slip past
    # the check and overwrite another input's output.
    tex_paths = [Path(p).resolve() for p in tex_paths]

    if fixes is None:
        fixes = load_fixes()

    # Output is named after the input's basename, so two inputs sharing one
    # would have the second overwrite the first and the pipeline would import
    # the same document twice. Fail up front instead.
    destinations = {}
    for tex_path in tex_paths:
        dest_dir = Path(output_dir) if output_dir is not None else default_output_dir(tex_path)
        dest = (dest_dir / tex_path.name).resolve()
        clash = destinations.get(dest)

        if clash == tex_path:
            raise PreprocessError(f"{tex_path} is listed more than once.")

        if clash is not None:
            # Not fixable by redirecting the output: --preprocess-dir/--outdir
            # sets one directory for every input, so it can only bring these
            # two closer together.
            raise PreprocessError(
                f"{tex_path} and {clash} are both named '{tex_path.name}', so they "
                f"would both preprocess to {dest}. Preprocess them in separate "
                f"runs, or rename one."
            )

        destinations[dest] = tex_path

    out_paths = []
    for tex_path in tex_paths:
        dest_dir = Path(output_dir) if output_dir is not None else default_output_dir(tex_path)
        out_path = preprocess_file(tex_path, dest_dir, fixes)
        print(f"Preprocessed {tex_path} -> {out_path}")
        out_paths.append(out_path)

    return out_paths
