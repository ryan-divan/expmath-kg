# lean-kg

Extracts Lean 4 source files into a structured knowledge graph (JSONL or JSON).
Each file produces records for commands, declarations, source proof/tactic trees
with intermediate goal states where Lean provides them, and messages - suitable
for downstream analysis, training data, or graph construction.

Current Lean versions: 
- v4.29.0-rc6
- v4.32.0-rc1

---

## Build

This assumes you have already installed Lean and have it in your path in your shell.

```
lake build
```

## Usage

The file layout that this tool assumes is that there is a project that contains a set of
Lean files that we want to process in some directory PROJECT_ROOT.  That would be the
directory for the project where we would have said "lake build" to build it.  That directory
would be where the .lake directory would reside that was produced during the project build.
Under PROJECT_ROOT, we assume there is a directory of sources that contain the actual Lean
files.  This might be PROJECT_ROOT/MyTheoryFiles, where under that we would have .lean files
and subdirectories containing other .lean files.  That is the CODE_ROOT directory.

For example, if this was the layout of our project:

MyMathProject/
  lakefile.toml
  lean-toolchain
  Main.lean
  MyTheoryFiles/
    Basic.lean
    Theorem1.lean
    Lemmas.lean
    SubTheory/
      Lemmas.lean

We could emit a JSON file for one of the files like this:

% lake exe lean-kg extract --root MyMathProject --file MyMathProject/MyTheoryFiles/Lemmas.lean --output outputDir/Lemmas.json --format json

The --output option is required to put the result in a file - otherwise it is emitted to the console.
### Lean Versions

Lean-kg must be built with the same lean version as the project it is pointed at. Sometimes you can
change the `lean-toolchain` of lean-kg and it will build and work. But across some lean versions
there are breaking changes for which lean-kg must be modified to continue to work. For certain lean
versions, we have duplicated versions of lean-kg located in the subdirectories `v4.32.0-rc1` or
`v4.29.0-rc6` with slight changes between them. This is a temporary solution and we are working on
a better way to deal with lean version changes. 

If you have a target lean version for which there is no a duplicated directory of lean-kg, you can
select the nearest versions for which there is a directory and try to build those for your version.
If this fails, let us know and we will work on a patch for that version.

### Batch mode

Say we want to process all of those files in that directory.  There is a shell script that runs the lean extractor
across the files for you:

% batch_runner.sh --project MyMathProject --root MyMathProject/MyTheoryFiles --outdir outputDir

This will invoke the tool on each of the files in the MyMathProject/MyTheoryFiles directory resulting in:

outputDir/Basic.json
          Theorem1.json
          Lemmas.json
          SubTheory/Lemmas.json

The directory hierarchy is reproduced to make sure we don't have files colliding with each other (e.g., the Lemmas.lean
name that appears twice in this example).

The batch mode assumes we want JSON instead of JSONL files.

### Detailed usage

```
lake exe lean-kg extract --root PROJECT_ROOT --file FILE [options]
```

`--root` is the project root (where `lean-toolchain` lives). `--file` is the
source file to extract.

Output goes to stdout as JSONL by default.

**Options:**

| Flag                       | Default      | Description                                                |
|----------------------------|--------------|------------------------------------------------------------|
| `--root PATH`              | *(required)* | Project root directory                                     |
| `--file PATH`              | *(required)* | Source file to extract                                     |
| `--format jsonl\|json`     | `jsonl`      | Output format                                              |
| `--output PATH`            | stdout       | Write output to a file                                     |
| `--allow-errors`           | off          | Continue past elaboration errors                           |
| `--include-values`         | off          | Include proof term `Expr` JSON                             |
| `--include-internal-exprs` | off          | Include Lean kernel `Expr` JSON for declarations and goals |
| `--search-path PATH`       | -            | Extra `.olean` search path (repeatable)                    |

### Validate JSONL output

```
lake exe lean-kg validate output.jsonl
```

Checks that every line is valid JSON, required envelope fields are present,
ids are unique, and cross-references (`command_id` on tactic/declaration records)
resolve. Exits 0 on success, 4 on validation failure.
