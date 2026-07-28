"""
Pre-processes LaTeX source files with latexpp: resolves \\input/\\include
directives and expands \\newcommand/\\newenvironment-defined macros.

The LaTeX KG pipelines (scripts/latex/latex_kg_from_src.py and
light_latex_kg_from_src.py) run this step themselves, so it does not normally
need to be run separately. Use this script to preprocess without building a
KG -- e.g. to inspect the flattened document, or to check whether a project
preprocesses cleanly at all.

Usage:
    python preprocess.py [--outdir <output_dir>] <tex_paths>

With no --outdir, each file is written to <project root>/cleantex/, the same
place the pipelines put it.
"""

import sys
import argparse

from expmath_kg.preprocess import PreprocessError, preprocess_paths


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess LaTeX files with latexpp: resolve \\input/\\include, "
                    "then expand \\newcommand/\\newenvironment macros."
    )
    parser.add_argument("tex_paths", nargs="+", help="LaTeX file(s) to preprocess")
    parser.add_argument("-o", "--outdir", default=None,
                        help="Directory to write preprocessed output into "
                             "(default: <project root>/cleantex)")
    args = parser.parse_args()

    try:
        preprocess_paths(args.tex_paths, args.outdir)
    except PreprocessError as e:
        print(f"Preprocessing failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
