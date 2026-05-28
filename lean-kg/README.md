# lean-kg

Extracts Lean 4 source files into a structured knowledge graph (JSONL or JSON).
Each file produces records for commands, declarations, source proof/tactic trees
with intermediate goal states where Lean provides them, and messages - suitable
for downstream analysis, training data, or graph construction.

Targets **Lean v4.29.0**.

---

## Build

```
lake build
```

## Usage

### Extract a single file

```
lake exe lean-kg extract --root PROJECT_ROOT --file FILE [options]
```

`--root` is the project root (where `lean-toolchain` lives). `--file` is the
source file to extract.

```
lake exe lean-kg extract --root . --file MyProofs.lean
```

Output goes to stdout as JSONL by default.

**Options:**

| Flag | Default | Description |
|------|---------|-------------|
| `--root PATH` | *(required)* | Project root directory |
| `--file PATH` | *(required)* | Source file to extract |
| `--format jsonl\|json` | `jsonl` | Output format |
| `--output PATH` | stdout | Write output to a file |
| `--allow-errors` | off | Continue past elaboration errors |
| `--include-values` | off | Include proof term `Expr` JSON |
| `--include-internal-exprs` | off | Include Lean kernel `Expr` JSON for declarations and goals |
| `--search-path PATH` | - | Extra `.olean` search path (repeatable) |

### Batch extract a directory

```
lake exe lean-kg batch --root PROJECT_ROOT --dir DIR [options]
```

Scans `DIR` recursively for `.lean` files and extracts each one, writing
`<stem>.jsonl` (or `.json`) into `--output-dir`. Failures on individual files
are logged but do not abort the batch.

**Options:**

| Flag | Default | Description |
|------|---------|-------------|
| `--root PATH` | *(required)* | Project root directory |
| `--dir PATH` | *(required)* | Directory to scan for `.lean` files |
| `--output-dir PATH` | same as `--dir` | Directory for output files |
| `--format jsonl\|json` | `jsonl` | Output format |
| `--allow-errors` | off | Continue past elaboration errors per file |
| `--include-internal-exprs` | off | Include Lean kernel `Expr` JSON for declarations and goals |
| `--resume` | off | Skip files whose output already exists |

### Validate JSONL output

```
lake exe lean-kg validate output.jsonl
```

Checks that every line is valid JSON, required envelope fields are present,
ids are unique, and cross-references (`command_id` on tactic/declaration records)
resolve. Exits 0 on success, 4 on validation failure.

---

## Output format

Each line (in JSONL mode) is a JSON object with an envelope plus a typed payload:

```
{"schema_version":"1.0.0","record":"<type>","source_file":"...","module":"...","id":"..."}
```

**Record types:**

| `record` | Description |
|----------|-------------|
| `metadata` | Extraction metadata (toolchain, git commit, timestamp) |
| `command` | One top-level Lean command (e.g. `theorem`, `def`, `#check`) |
| `declaration` | A name introduced into the environment by a command |
| `tactic` | One source proof/tactic node, with tree links and goal states where Lean provides them |
| `file_summary` | Counts and status for the whole file |

### Example

Given `mp_example.lean`:

```lean
theorem mp_example (P Q : Prop) : P → (P → Q) → Q := by
  intro hP
  intro hPQ
  exact hPQ hP
```

```
lake exe lean-kg extract --root . --file tests/fixtures/mp_example.lean
```

Produces (abbreviated):

```jsonl
{"schema_version":"1.0.0","record":"metadata","source_file":"...","module":"..."}
{"schema_version":"1.0.0","record":"command","id":"cmd-000001","source":"theorem mp_example ...","declarations":[...],"tactics":[...]}
{"schema_version":"1.0.0","record":"declaration","id":"decl-000001","command_id":"cmd-000001","name":"mp_example","kind":"theorem","type_pretty":"∀ (P Q : Prop), P → (P → Q) → Q"}
{"schema_version":"1.0.0","record":"tactic","id":"tac-000001-000003","command_id":"cmd-000001","parent_id":"tac-000001-000002","next_sibling_id":"tac-000001-000004","role":"tactic","source":"intro hP","is_user_facing":true,"goals_before":[...],"goals_after":[...]}
...
{"schema_version":"1.0.0","record":"file_summary","status":"ok","command_count":1,"declaration_count":1,"tactic_count":6}
```

The tactic output is syntax-first: proof blocks, tactic sequences, branch
bullets, and user-written tactic invocations form a source tree via
`parent_id`, ordered `child_ids`, `prev_sibling_id`, and `next_sibling_id`.
The `role` field distinguishes `"proof"`, `"sequence"`, `"branch"`, and
`"tactic"` nodes. `goals_before` and `goals_after` are attached where a source
tactic can be matched to Lean elaboration `TacticInfo`; `elaboration_matched`
records whether that attachment succeeded. Goal targets and hypothesis types
include compact surface ASTs such as:

```json
{"type":"op","op":"→","args":[{"type":"ident","name":"P"},{"type":"ident","name":"Q"}]}
```

Lean kernel `Expr` JSON is omitted by default and is only emitted with
`--include-internal-exprs` (or proof/definition values with `--include-values`).

---

## Running tests

```
lake exe lean-kg-test
```

67 tests covering schema encoding, source utilities, expression serialization,
frontend parsing, declaration extraction, tactic/goal extraction, JSONL format,
validator, and batch mode.
