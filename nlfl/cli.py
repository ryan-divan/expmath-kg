"""Command-line entry points.

Usage:
    python3 -m nlfl parse-fl  --pairs <corpus.json> [--report] [--name NAME]
    python3 -m nlfl parse-nl  --pairs <corpus.json> [--report] [--id ID]
    python3 -m nlfl compare   --pairs <corpus.json> --name NAME
    python3 -m nlfl features  --pairs <corpus.json> --out features.csv [--relative]
    python3 -m nlfl eval      --pairs <corpus.json> [--out report.json]
    python3 -m nlfl cluster   --features features.csv [--out cluster.json]
    python3 -m nlfl manifest  [--out manifest.json]
    python3 -m nlfl index     [--refresh]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_CORPUS = "formalizes_multi_export/combined_pairs.json"


def _load(path: str) -> list[dict]:
    return json.loads(Path(path).read_text())


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pairs", default=DEFAULT_CORPUS,
                        help="pair-corpus JSON export")
    parser.add_argument("--limit", type=int, default=None,
                        help="only the first N pairs")


def cmd_parse_fl(args: argparse.Namespace) -> int:
    from . import ir
    from .fl import decl, parse

    pairs = _load(args.pairs)[: args.limit]
    if args.name:
        for pair in pairs:
            properties = pair["formal_language_entity"]["properties"]
            if properties.get("name") == args.name:
                result = decl.from_properties(properties)
                print(parse.statement_text(properties))
                print()
                print(result.tree.pretty())
                print()
                print("skeleton:", result.skeleton())
                print("stats:", json.dumps(result.stats, indent=2))
                return 0
        print(f"no declaration named {args.name!r}", file=sys.stderr)
        return 1

    parsed = surface = 0
    failures: dict[str, int] = {}
    sizes: list[int] = []
    for pair in pairs:
        properties = pair["formal_language_entity"]["properties"]
        try:
            result = decl.from_properties(properties)
        except Exception as error:
            failures[type(error).__name__] = failures.get(type(error).__name__, 0) + 1
            continue
        parsed += 1
        surface += result.stats.get("surface_parsed", 0)
        sizes.append(result.stats["tree_size"])
        if result.surface_error:
            key = str(result.surface_error).split(" at ")[0][:44]
            failures[key] = failures.get(key, 0) + 1

    print(f"declarations lowered   {parsed} / {len(pairs)}")
    print(f"surface parse rate     {surface / max(parsed, 1):.1%}")
    if sizes:
        print(f"IR tree size           mean {sum(sizes) / len(sizes):.0f}  "
              f"max {max(sizes)}")
    if args.report and failures:
        print("\nsurface failures:")
        for reason, count in sorted(failures.items(), key=lambda kv: -kv[1])[:12]:
            print(f"  {count:5d}  {reason}")
    return 0


def cmd_parse_nl(args: argparse.Namespace) -> int:
    from .nl import cnl

    pairs = _load(args.pairs)[: args.limit]
    entities = {}
    for pair in pairs:
        properties = pair["natural_language_entity"]["properties"]
        entities[str(properties.get("id"))] = properties

    if args.id:
        properties = entities.get(args.id)
        if properties is None:
            print(f"no statement with id {args.id!r}", file=sys.stderr)
            return 1
        result = cnl.from_content(properties.get("content") or "")
        print(properties.get("content"))
        print()
        for clause in result.clauses:
            print(f"  {clause.kind:<11} {clause.rule:<16} {clause.node}")
        print()
        print(result.tree.pretty())
        print("\nstats:", json.dumps(result.stats, indent=2))
        return 0

    sentences = unmatched = spans = unused = 0
    rules: dict[str, int] = {}
    for properties in entities.values():
        stats = cnl.from_content(properties.get("content") or "").stats
        sentences += stats.get("sentences", 0)
        unmatched += stats.get("unmatched_sentences", 0)
        spans += stats.get("math_spans", 0)
        unused += stats.get("math_spans_unused", 0)
        for key, value in stats.items():
            if key.startswith("rule_"):
                rules[key[5:]] = rules.get(key[5:], 0) + value

    print(f"statements             {len(entities)}")
    print(f"sentence match rate    {1 - unmatched / max(sentences, 1):.1%}")
    print(f"math spans consumed    {1 - unused / max(spans, 1):.1%}")
    if args.report:
        print("\nrule firings:")
        for rule, count in sorted(rules.items(), key=lambda kv: -kv[1]):
            print(f"  {count:5d}  {rule}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    from . import pipeline
    from .metrics import structural

    pairs = _load(args.pairs)
    engine = pipeline.Engine()
    for pair in pairs:
        properties = pair["formal_language_entity"]["properties"]
        if properties.get("name") != args.name:
            continue
        nl = engine.natural(pair["natural_language_entity"]["properties"])
        fl = engine.formal(properties)
        print("NL:", nl.tree)
        print()
        print("FL:", fl.tree)
        print()
        for key, value in engine.compare(nl, fl).items():
            print(f"  {key:<34} {value:.4f}" if value == value
                  else f"  {key:<34}    nan")
        print()
        alignment = structural.align(nl.tree, fl.tree)
        print("alignment (best pairs):")
        for line in alignment.readable():
            print("   ", line)
        return 0
    print(f"no declaration named {args.name!r}", file=sys.stderr)
    return 1


def cmd_features(args: argparse.Namespace) -> int:
    from . import pipeline

    records, report = pipeline.run(args.pairs, limit=args.limit)
    rows = [record.as_row() for record in records]
    if args.relative:
        for row, extra in zip(rows, pipeline.relative_features(rows)):
            row.update(extra)
    pipeline.write_csv(rows, args.out)
    print(report.summary())
    print()
    print(f"wrote {len(rows)} rows x {len(rows[0]) if rows else 0} columns "
          f"to {args.out}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from . import eval as evaluation

    result, rows = evaluation.run(args.pairs, limit=args.limit, seed=args.seed)
    print(result.summary(top=args.top))
    print("coverage over positives:")
    for key, value in result.coverage.items():
        print(f"  {key:<28} {value:.3f}" if value == value
              else f"  {key:<28}   nan")
    if args.out:
        Path(args.out).write_text(json.dumps(result.to_dict(), indent=2))
        print(f"\nwrote {args.out}")
    if args.rows:
        from . import pipeline

        pipeline.write_csv(rows, args.rows)
        print(f"wrote {args.rows}")
    return 0


def cmd_cluster(args: argparse.Namespace) -> int:
    from . import cluster

    result, _ = cluster.run(args.features, max_components=args.max_components,
                            seed=args.seed)
    print(result.summary())
    print()
    for summary in result.clusters:
        distinctive = ", ".join(f"{d['feature']} {d['z']:+.2f}"
                                for d in summary["distinctive"][:4])
        print(f"cluster {summary['cluster']}  n={summary['size']}")
        print(f"  distinctive  {distinctive}")
        print(f"  kinds        {summary['kinds']}")
    if args.out:
        Path(args.out).write_text(json.dumps(result.to_dict(), indent=2))
        print(f"\nwrote {args.out}")
    return 0


def cmd_manifest(args: argparse.Namespace) -> int:
    from . import pipeline

    payload = pipeline.manifest()
    text = json.dumps(payload, indent=2)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    from .ground import nameindex

    index = nameindex.build(refresh=args.refresh)
    print(f"indexed {len(index)} formal constant names")
    for phrase in ("uniformly integrable", "measurable", "complete space",
                   "hilbert space", "martingale"):
        candidates = index.lookup(phrase)
        best = (f"{candidates[0].name} ({candidates[0].score:.2f})"
                if candidates else "unresolved")
        print(f"  {phrase:<22} -> {best}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nlfl", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    fl = subparsers.add_parser("parse-fl", help="parse Lean declarations")
    _add_common(fl)
    fl.add_argument("--name", help="show one declaration by name")
    fl.add_argument("--report", action="store_true", help="list failure modes")
    fl.set_defaults(handler=cmd_parse_fl)

    nl = subparsers.add_parser("parse-nl", help="parse LaTeX statements")
    _add_common(nl)
    nl.add_argument("--id", help="show one statement by entity id")
    nl.add_argument("--report", action="store_true", help="list rule firings")
    nl.set_defaults(handler=cmd_parse_nl)

    compare = subparsers.add_parser("compare", help="compare one pair in detail")
    _add_common(compare)
    compare.add_argument("--name", required=True)
    compare.set_defaults(handler=cmd_compare)

    features = subparsers.add_parser("features", help="emit the feature table")
    _add_common(features)
    features.add_argument("--out", default="nlfl_features.csv")
    features.add_argument("--relative", action="store_true",
                          help="add within-statement rank and z transforms")
    features.set_defaults(handler=cmd_features)

    evaluate = subparsers.add_parser("eval", help="score against constructed negatives")
    _add_common(evaluate)
    evaluate.add_argument("--out", help="write the JSON report here")
    evaluate.add_argument("--rows", help="write the scored rows here")
    evaluate.add_argument("--seed", type=int, default=0)
    evaluate.add_argument("--top", type=int, default=15)
    evaluate.set_defaults(handler=cmd_eval)

    clustering = subparsers.add_parser(
        "cluster", help="GMM clustering and metric learning over a feature table")
    clustering.add_argument("--features", default="nlfl_features.csv")
    clustering.add_argument("--max-components", type=int, default=8)
    clustering.add_argument("--seed", type=int, default=0)
    clustering.add_argument("--out", help="write the JSON result here")
    clustering.set_defaults(handler=cmd_cluster)

    manifest = subparsers.add_parser("manifest", help="emit the feature manifest")
    manifest.add_argument("--out")
    manifest.set_defaults(handler=cmd_manifest)

    index = subparsers.add_parser("index", help="build the grounding name index")
    index.add_argument("--refresh", action="store_true")
    index.set_defaults(handler=cmd_index)

    args = parser.parse_args(argv)
    return args.handler(args)
