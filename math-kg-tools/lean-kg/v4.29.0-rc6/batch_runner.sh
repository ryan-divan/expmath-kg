#!/usr/bin/env bash
set -euo pipefail

# project is the root of the target project that has the .lake
# directory
PROJECT=""

# root is the root directory of the files we care about. this is
# likely a subdirectory under the project directory
ROOT=""

# root output directory.  the directory hierarchy under ROOT will
# be reproduced here.
OUTDIR=""

# number of files to extract in parallel.
# DEFAULT: 1.  Be careful - even if you have N cores, the memory requirements
# per core may be high, so using less than maximum cores is recommended
# especially on complex Mathlib projects.
JOBS="1"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --project) PROJECT="$2";  shift 2 ;;
        --root)    ROOT="$2";     shift 2 ;;
        --outdir)  OUTDIR="$2";   shift 2 ;;
        --jobs)    JOBS="$2";     shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

# bail out if missing arguments
if [[ -z "$PROJECT" || -z "$ROOT" || -z "$OUTDIR" ]]; then
    echo "Usage: $0 --project DIR --root DIR --outdir OUTDIR [--jobs N]" >&2
    exit 1
fi

if ! [[ "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "--jobs must be a positive integer" >&2
    exit 1
fi

# Strip trailing slash
ROOT="${ROOT%/}"

# we record failures in a .failures directory in the output location.
# this allows us to go back and see why any given file failed to be
# processed.
FAILDIR="$OUTDIR/.failures"
INPUTS_FILE="$(mktemp)"
trap 'rm -f "$INPUTS_FILE"' EXIT

# make sure we have the required directories for the outputs and failures
mkdir -p "$OUTDIR"
rm -rf "$FAILDIR"
mkdir -p "$FAILDIR"

# look for all .lean fules under the root directory
find "$ROOT" -type f -name '*.lean' -print0 > "$INPUTS_FILE"
TOTAL_FILES="$(tr -cd '\0' < "$INPUTS_FILE" | wc -c | tr -d '[:space:]')"

if [[ "$TOTAL_FILES" -eq 0 ]]; then
    echo "No .lean files found under $ROOT"
    echo "Total files: 0"
    echo "Successful/skipped: 0"
    echo "Failed: 0"
    exit 0
fi

export PROJECT ROOT OUTDIR FAILDIR

# we use xargs to run in parallel.  this is not quite as elegant as GNU
# parallel, but GNU parallel has the weird license demanding citations
# and we don't want to violate that in case someone uses this and then
# forgets.
set +e
xargs -0 -n 1 -P "$JOBS" bash -c '
    infile="$1"
    rel="${infile#"$ROOT"/}"
    rel_out="${rel%.lean}.json"
    outfile="$OUTDIR/$rel_out"
    fail_base="$FAILDIR/$rel"
    fail_log="${fail_base}.stderr"
    fail_marker="${fail_base}.failed"
    tmpfile="${outfile}.tmp.$$"

    if [[ -e "$outfile" ]]; then
        printf "SKIPPING: %s already exists\n" "$outfile"
        exit 0
    fi

    mkdir -p "$(dirname "$outfile")" "$(dirname "$fail_log")"
    rm -f "$tmpfile" "$fail_log" "$fail_marker"

    # this is where we run the extractor.  If the extractor arguments change, this is what
    # we need to tweak
    if lake exe lean-kg extract --root "$PROJECT" --file "$infile" --output "$tmpfile" --format json 2> "$fail_log"; then
        if mv "$tmpfile" "$outfile"; then
            rm -f "$fail_log"
            exit 0
        fi

        status="$?"
        rm -f "$tmpfile"
        printf "Failed to move %s to %s\n" "$tmpfile" "$outfile" >> "$fail_log"
        printf "%s\n" "$status" > "$fail_marker"
        printf "FAILED: %s (see %s)\n" "$infile" "$fail_log" >&2
        exit "$status"
    fi

    status="$?"
    rm -f "$tmpfile"
    printf "%s\n" "$status" > "$fail_marker"
    printf "FAILED: %s (see %s)\n" "$infile" "$fail_log" >&2
    exit "$status"
' _ < "$INPUTS_FILE"
XARGS_STATUS="$?"
set -e

# final reporting : how many failures vs successes, report stats and
# then finish up.
FAILURE_COUNT=0
while IFS= read -r -d '' _; do
    FAILURE_COUNT=$((FAILURE_COUNT + 1))
done < <(find "$FAILDIR" -type f -name '*.failed' -print0)

if [[ "$XARGS_STATUS" -ne 0 && "$FAILURE_COUNT" -eq 0 ]]; then
    echo "xargs failed with status $XARGS_STATUS" >&2
    exit "$XARGS_STATUS"
fi

SUCCESS_COUNT=$((TOTAL_FILES - FAILURE_COUNT))

echo "Total files: $TOTAL_FILES"
echo "Successful/skipped: $SUCCESS_COUNT"
echo "Failed: $FAILURE_COUNT"

if [[ "$FAILURE_COUNT" -gt 0 ]]; then
    SUMMARY_FILE="$FAILDIR/summary.txt"
    : > "$SUMMARY_FILE"
    echo "Failed files:"

    while IFS= read -r -d '' marker; do
        rel="${marker#"$FAILDIR"/}"
        rel="${rel%.failed}"
        status="$(< "$marker")"
        log_path="$FAILDIR/${rel}.stderr"
        echo "  $rel (exit $status)"
        printf "%s\texit=%s\tlog=%s\n" "$rel" "$status" "$log_path" >> "$SUMMARY_FILE"
    done < <(find "$FAILDIR" -type f -name '*.failed' -print0)

    echo "Failure logs written under $FAILDIR"
    exit 1
fi

if [[ "$XARGS_STATUS" -ne 0 ]]; then
    echo "xargs failed with status $XARGS_STATUS" >&2
    exit "$XARGS_STATUS"
fi
