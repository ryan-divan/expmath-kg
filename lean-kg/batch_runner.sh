#!/usr/bin/env bash
set -euo pipefail

PROGRAM="lake exe lean-kg extract"

# project is the root of the target project that has the .lake
# directory
PROJECT=""

# root is the root directory of the files we care about. this is
# likely a subdirectory under the project directory
ROOT=""

# root output directory.  the directory hierarchy under ROOT will
# be reproduced here.
OUTDIR=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --project) PROJECT="$2";  shift 2 ;;
        --root)    ROOT="$2";     shift 2 ;;
        --outdir)  OUTDIR="$2";   shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

# bail out if missing arguments
if [[ -z "$PROJECT" || -z "$ROOT" || -z "$OUTDIR" ]]; then
    echo "Usage: $0 --project DIR --root DIR --outdir OUTDIR" >&2
    exit 1
fi

# Strip trailing slash
ROOT="${ROOT%/}"

# Walk every .lean file under ROOT
find "$ROOT" -type f -name '*.lean' -print0 | while IFS= read -r -d '' infile; do
    rel="${infile#"$ROOT"/}"
    rel_out="${rel%.lean}.json"
    outfile="$OUTDIR/$rel_out"

    if [[ ! -e "$outfile" ]]; then
        mkdir -p "$(dirname "$outfile")"
        $PROGRAM --root $PROJECT --file "$infile" --output "$outfile" --format json
    else
        echo "SKIPPING: $outfile already exists"
    fi

    done
