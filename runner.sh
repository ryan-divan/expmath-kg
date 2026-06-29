#!/usr/bin/env bash
set -euo pipefail

neo4j=0; outdir=""; inputs=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --neo4j) neo4j=1; shift ;;
    -o|--output) outdir="$2"; shift 2 ;;
    *) inputs+=("$1"); shift ;;
  esac
done
[[ -n "$outdir" && ${#inputs[@]} -gt 0 ]] || { echo "usage: $0 [--neo4j] -o OUTDIR INPUT.tex..." >&2; exit 1; }

tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT; mkdir -p "$outdir"
semantic_files=()
for i in "${!inputs[@]}"; do
  f="$tmp/semantic_$i.json"
  ./latex-tree-dump/target/debug/latex-tree-dump -i "${inputs[$i]}" --mode semantic-json > "$f" || true
  semantic_files+=("$f")
done

if [[ ${#semantic_files[@]} -eq 1 ]]; then cp "${semantic_files[0]}" "$tmp/semantic.json"; else ./latex-tree-dump/target/debug/latex-dump-merge -o "$tmp/semantic.json" "${semantic_files[@]}"; fi
./latex-tree-dump/target/debug/latex-kg --json "$tmp/semantic.json" > "$tmp/kg.json"
python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); k=json.load(open(sys.argv[2])); k["provenance"]=s.get("provenance"); json.dump(k,open(sys.argv[2],"w"))' "$tmp/semantic.json" "$tmp/kg.json"
python3 pytools/extractor.py "$tmp/kg.json" "$outdir/final.json"
if [[ "$neo4j" == 1 ]]; then python3 pytools/neo4j_formatter.py "$outdir/final.json" "$outdir/neo4j"; fi
