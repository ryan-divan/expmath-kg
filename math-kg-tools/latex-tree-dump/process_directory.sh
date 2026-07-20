#!/bin/bash

(( $# != 3 )) && { echo "Usage: $0 <latex source directory> <merged filename> <kg json filename>"; exit 1; }

SOURCE_PATH=$1
MERGE_FILE=$2
KG_FILE=$3

for file in "$SOURCE_PATH"/*.tex; do
    FILENAME="${file##*/}"
    OUTFILE="${FILENAME%.*}.json"
    echo "Mapping $FILENAME to $OUTFILE"
    ./target/debug/latex-tree-dump --input "$file" > output/$OUTFILE
    echo "Merging $OUTFILE into $MERGE_FILE"
    if [ -e "$MERGE_FILE" ]; then
        ./target/debug/latex-dump-merge --base "$MERGE_FILE" --output "$MERGE_FILE" "output/$OUTFILE"
    else
        ./target/debug/latex-dump-merge --output "$MERGE_FILE" "output/$OUTFILE"
    fi
done