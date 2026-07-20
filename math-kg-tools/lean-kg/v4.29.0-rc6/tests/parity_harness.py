#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_DIR = REPO_ROOT / "tests" / "parity" / "golden"
LEAN_KG_BIN = REPO_ROOT / ".lake" / "build" / "bin" / "lean-kg"

FIXTURES = [
    {
        "name": "simple_def",
        "file": "tests/fixtures/simple_def.lean",
        "allow_errors": False,
    },
    {
        "name": "mp_example",
        "file": "tests/fixtures/mp_example.lean",
        "allow_errors": False,
    },
    {
        "name": "constructor_example",
        "file": "tests/fixtures/constructor_example.lean",
        "allow_errors": False,
    },
    {
        "name": "struct_example",
        "file": "tests/fixtures/struct_example.lean",
        "allow_errors": False,
    },
    {
        "name": "prop_syntax",
        "file": "tests/fixtures/prop_syntax.lean",
        "allow_errors": False,
    },
    {
        "name": "bad_import",
        "file": "tests/fixtures/bad_import.lean",
        "allow_errors": True,
    },
    {
        "name": "proof_dependency_example",
        "file": "tests/fixtures/proof_dependency_example.lean",
        "allow_errors": False,
    },
]

VOLATILE_METADATA_KEYS = {
    "cli_args",
    "extracted_at",
    "extractor_version",
    "lake_manifest_hash",
    "lean_version",
    "project_git_commit",
    "schema_version",
    "toolchain",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and check Lean KG parity goldens.",
    )
    parser.add_argument(
        "--write-goldens",
        action="store_true",
        help="write normalized extractor output into tests/parity/golden",
    )
    parser.add_argument(
        "--fixture",
        action="append",
        choices=[fixture["name"] for fixture in FIXTURES],
        help="restrict to one or more named fixtures",
    )
    return parser.parse_args()


def normalize_string(value: str) -> str:
    normalized = value.replace(str(Path.home()), "<HOME>")
    normalized = normalized.replace(str(REPO_ROOT), "<REPO_ROOT>")
    return normalized


def normalize_json(value: Any, path: tuple[str, ...] = ()) -> Any:
    if isinstance(value, dict):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if path == ("metadata",) and key in VOLATILE_METADATA_KEYS:
                continue
            normalized[key] = normalize_json(item, path + (key,))
        return normalized
    if isinstance(value, list):
        return [normalize_json(item, path + ("[]",)) for item in value]
    if isinstance(value, str):
        return normalize_string(value)
    return value


def dump_json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def run_extract(fixture: dict[str, Any]) -> Any:
    if not LEAN_KG_BIN.exists():
        raise RuntimeError(
            f"missing extractor binary at {LEAN_KG_BIN}; run 'lake build lean-kg' first"
        )

    command = [
        str(LEAN_KG_BIN),
        "extract",
        "--root",
        ".",
        "--file",
        fixture["file"],
        "--format",
        "json",
    ]
    if fixture["allow_errors"]:
        command.append("--allow-errors")

    proc = subprocess.run(
        command,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"extract failed for {fixture['name']} with exit code {proc.returncode}:\n{proc.stderr}"
        )
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"invalid JSON from extractor for {fixture['name']}: {exc}\nSTDERR:\n{proc.stderr}"
        ) from exc


def first_diff(expected: Any, actual: Any, path: str = "$") -> str | None:
    if type(expected) is not type(actual):
        return f"{path}: expected {type(expected).__name__}, got {type(actual).__name__}"

    if isinstance(expected, dict):
        expected_keys = set(expected)
        actual_keys = set(actual)
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        if missing:
            return f"{path}: missing keys {missing}"
        if extra:
            return f"{path}: unexpected keys {extra}"
        for key in sorted(expected):
            diff = first_diff(expected[key], actual[key], f"{path}.{key}")
            if diff is not None:
                return diff
        return None

    if isinstance(expected, list):
        if len(expected) != len(actual):
            return f"{path}: expected list length {len(expected)}, got {len(actual)}"
        for index, (expected_item, actual_item) in enumerate(zip(expected, actual)):
            diff = first_diff(expected_item, actual_item, f"{path}[{index}]")
            if diff is not None:
                return diff
        return None

    if expected != actual:
        return f"{path}: expected {expected!r}, got {actual!r}"

    return None


def selected_fixtures(names: list[str] | None) -> list[dict[str, Any]]:
    if not names:
        return FIXTURES
    chosen = set(names)
    return [fixture for fixture in FIXTURES if fixture["name"] in chosen]


def write_goldens(fixtures: list[dict[str, Any]]) -> int:
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    for fixture in fixtures:
        normalized = normalize_json(run_extract(fixture))
        out_path = GOLDEN_DIR / f"{fixture['name']}.json"
        out_path.write_text(dump_json(normalized), encoding="utf-8")
        print(f"wrote {out_path.relative_to(REPO_ROOT)}")
    return 0


def check_goldens(fixtures: list[dict[str, Any]]) -> int:
    failures = 0
    for fixture in fixtures:
        golden_path = GOLDEN_DIR / f"{fixture['name']}.json"
        if not golden_path.exists():
            print(
                f"MISSING {golden_path.relative_to(REPO_ROOT)}; run with --write-goldens",
                file=sys.stderr,
            )
            failures += 1
            continue

        expected = json.loads(golden_path.read_text(encoding="utf-8"))
        actual = normalize_json(run_extract(fixture))
        diff = first_diff(expected, actual)
        if diff is None:
            print(f"PASS {fixture['name']}")
        else:
            print(f"FAIL {fixture['name']}: {diff}", file=sys.stderr)
            failures += 1

    return 1 if failures else 0


def main() -> int:
    args = parse_args()
    fixtures = selected_fixtures(args.fixture)
    if args.write_goldens:
        return write_goldens(fixtures)
    return check_goldens(fixtures)


if __name__ == "__main__":
    raise SystemExit(main())
