"""Select small representative multi-FL groups for qualitative inspection."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
EXPORT = ROOT / "formalizes_multi_export"
SCAFFOLD_RE = re.compile(
    r"\\begin\{[^}]*\}(?:\[[^\]]*\])?"
    r"|\\end\{[^}]*\}"
    r"|\\label\{[^}]*\}"
    r"|\\lean\{[^}]*\}"
    r"|\\uses\{[^}]*\}"
    r"|\\leanok\b"
)


def compact(text: str | None, limit=1800) -> str:
    value = re.sub(r"\s+", " ", text or "").strip()
    return value if len(value) <= limit else value[:limit] + " ..."


def main() -> None:
    pairs = json.loads((EXPORT / "combined_pairs.json").read_text(encoding="utf-8"))
    rules = pd.read_csv(EXPORT / "combined_features.csv")
    llm = pd.read_csv(EXPORT / "combined_features_llm.csv").rename(
        columns={c: f"{c}_llm" for c in ["c_NL_to_FL", "c_FL_to_NL", "sum_text"]}
    )
    features = rules.merge(
        llm[["instance_id", "c_NL_to_FL_llm", "c_FL_to_NL_llm", "sum_text_llm"]],
        on="instance_id",
        validate="one_to_one",
    )
    pair_by_instance = {p["formalizes_edge"]["id"]: p for p in pairs}
    rows = []
    for pair in pairs:
        rows.append(
            {
                "instance_id": pair["formalizes_edge"]["id"],
                "source_database": pair["source_database"],
                "nl_id": pair["natural_language_entity"]["properties"].get("id"),
            }
        )
    identity = pd.DataFrame(rows)
    features = features.merge(identity, on=["instance_id", "nl_id"], validate="one_to_one")
    features["group_id"] = features["source_database"] + "::" + features["nl_id"].astype(str)

    topology = pd.read_csv(OUT / "multi_group_topologies.csv")
    topology["group_id"] = topology["source_database"] + "::" + topology["nl_id"].astype(str)
    category_by_group = topology.set_index("group_id")["category"].to_dict()

    chosen = []
    for category in [
        "no_internal_dependencies",
        "dependency_chain",
        "disconnected_with_dependencies",
        "connected_dense_or_cyclic",
    ]:
        candidates = []
        for group_id, group in features.groupby("group_id"):
            if category_by_group.get(group_id) != category or len(group) > 4:
                continue
            rules_top = set(group.loc[group["sum_text"] == group["sum_text"].max(), "instance_id"])
            llm_top = set(group.loc[group["sum_text_llm"] == group["sum_text_llm"].max(), "instance_id"])
            disagree = not bool(rules_top & llm_top)
            spread = float(group["sum_text"].max() - group["sum_text"].min())
            candidates.append((int(disagree), spread, -len(group), group_id))
        if candidates:
            chosen.append(max(candidates)[-1])

    lines = ["# Representative multi-FL cases", ""]
    for group_id in chosen:
        group = features[features["group_id"] == group_id].sort_values("fl_dependency_outdegree", ascending=False)
        first_pair = pair_by_instance[group.iloc[0]["instance_id"]]
        nl = first_pair["natural_language_entity"]["properties"]
        lines.extend(
            [
                f"## {category_by_group[group_id]} — {group_id}",
                "",
                f"NL ({nl.get('subkind') or nl.get('kind')}): {compact(SCAFFOLD_RE.sub(' ', nl.get('content', '')))}",
                "",
            ]
        )
        for _, row in group.iterrows():
            pair = pair_by_instance[row["instance_id"]]
            fl = pair["formal_language_entity"]["properties"]
            lines.extend(
                [
                    f"### {fl.get('name')}",
                    "",
                    f"- Lean: `{compact(fl.get('statement') or fl.get('content'), 1200)}`",
                    f"- Internal dependency degree: in={int(row['fl_dependency_indegree'])}, out={int(row['fl_dependency_outdegree'])}",
                    f"- Rules overlap (NL→FL, FL→NL, sum): {row['c_NL_to_FL']:.3f}, {row['c_FL_to_NL']:.3f}, {row['sum_text']:.3f}",
                    f"- LLM overlap (NL→FL, FL→NL, sum): {row['c_NL_to_FL_llm']:.3f}, {row['c_FL_to_NL_llm']:.3f}, {row['sum_text_llm']:.3f}",
                    "",
                ]
            )
    (OUT / "case_gallery.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"chosen": chosen, "output": "case_gallery.md"}, indent=2))


if __name__ == "__main__":
    main()
