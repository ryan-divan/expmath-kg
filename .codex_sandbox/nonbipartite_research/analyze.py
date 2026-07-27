"""Read-only audit of the exported NL--FL pair dataset.

All outputs stay inside .codex_sandbox/nonbipartite_research.  The script does
not import or modify project code; it only reads existing exports.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    balanced_accuracy_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
EXPORT = ROOT / "formalizes_multi_export"

METRIC_FEATURES = [
    "nl_indeg",
    "fl_indeg",
    "indeg_ratio",
    "indeg_ratio_raw",
    "nl_depcount",
    "fl_depcount_total",
    "fl_depcount_project",
    "nl_depcount_pct",
    "fl_depcount_project_pct",
    "depcount_absdiff",
    "c_NL_to_FL",
    "c_FL_to_NL",
    "sum_text",
    "absdiff_text",
]

PAIR_FEATURES = [
    "fl_indeg",
    "fl_depcount_total",
    "fl_depcount_project",
    "c_NL_to_FL",
    "c_FL_to_NL",
    "fl_dependency_indegree",
    "fl_dependency_outdegree",
]

SCAFFOLD_RE = re.compile(
    r"\\begin\{[^}]*\}(?:\[[^\]]*\])?"
    r"|\\end\{[^}]*\}"
    r"|\\label\{[^}]*\}"
    r"|\\lean\{[^}]*\}"
    r"|\\uses\{[^}]*\}"
    r"|\\leanok\b"
)


def ast_stats(raw: str | None) -> dict[str, float]:
    result = {
        "lean_ast_nodes": 0.0,
        "lean_ast_depth": 0.0,
        "lean_binders": 0.0,
        "lean_foralls": 0.0,
        "lean_exists": 0.0,
        "lean_logic_connectives": 0.0,
        "lean_relations": 0.0,
        "lean_distinct_globals": 0.0,
    }
    if not raw:
        return result
    try:
        root = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return result

    globals_: set[str] = set()
    relation_ops = {"=", "≠", "<", "≤", ">", "≥", "∈", "⊆"}
    logic_ops = {"∧", "∨", "→", "↔", "¬"}

    def visit(node, depth=1):
        if isinstance(node, dict):
            result["lean_ast_nodes"] += 1
            result["lean_ast_depth"] = max(result["lean_ast_depth"], depth)
            if node.get("type") == "binder":
                result["lean_binders"] += 1
                if node.get("kind") == "forall":
                    result["lean_foralls"] += 1
            if node.get("name") == "Exists":
                result["lean_exists"] += 1
            if node.get("op") in logic_ops:
                result["lean_logic_connectives"] += 1
            if node.get("op") in relation_ops:
                result["lean_relations"] += 1
            if node.get("type") == "global" and node.get("name"):
                globals_.add(str(node["name"]))
            for value in node.values():
                visit(value, depth + 1)
        elif isinstance(node, list):
            for value in node:
                visit(value, depth + 1)

    visit(root)
    result["lean_distinct_globals"] = float(len(globals_))
    return result


def nl_stats(content: str | None) -> dict[str, float]:
    text = SCAFFOLD_RE.sub(" ", content or "")
    return {
        "nl_word_count": float(len(re.findall(r"[A-Za-z]+", text))),
        "nl_math_span_count": float(len(re.findall(r"\$[^$]*\$", text))),
        "nl_sentence_count": float(max(1, len(re.findall(r"[.!?](?:\s|$)", text)))),
        "nl_coordination_markers": float(
            len(re.findall(r"\b(?:and|or|equivalently|respectively|moreover|furthermore)\b", text, re.I))
        ),
        "nl_case_markers": float(len(re.findall(r"\b(?:case|cases|either|otherwise)\b", text, re.I))),
    }


def load() -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    rules = pd.read_csv(EXPORT / "combined_features.csv")
    llm = pd.read_csv(EXPORT / "combined_features_llm.csv")
    pairs = json.loads((EXPORT / "combined_pairs.json").read_text(encoding="utf-8"))

    pair_rows = []
    for pair in pairs:
        nl = pair["natural_language_entity"]["properties"]
        fl = pair["formal_language_entity"]["properties"]
        row = {
            "instance_id": pair["formalizes_edge"]["id"],
            "source_database": pair["source_database"],
            "nl_id_pair": nl.get("id"),
            "fl_id_pair": fl.get("id"),
            "fl_name": fl.get("name"),
            "fl_kind": fl.get("kind"),
            "nl_subkind": nl.get("subkind"),
            "lean_ref_count": len(nl.get("lean_refs") or []),
            **ast_stats(fl.get("type_syntax")),
            **nl_stats(nl.get("content")),
        }
        pair_rows.append(row)
    pair_df = pd.DataFrame(pair_rows)
    if pair_df["instance_id"].duplicated().any():
        raise ValueError("instance_id is not unique in combined_pairs.json")
    rules = rules.merge(pair_df, on="instance_id", how="left", validate="one_to_one")
    rules["group_id"] = rules["source_database"] + "::" + rules["nl_id"].astype(str)
    llm = llm.merge(
        pair_df[["instance_id", "source_database"]], on="instance_id", how="left", validate="one_to_one"
    )
    llm["group_id"] = llm["source_database"] + "::" + llm["nl_id"].astype(str)
    return rules, llm, pairs


def topology_summary() -> tuple[dict, pd.DataFrame]:
    records = []
    for db_dir in sorted(p for p in EXPORT.iterdir() if p.is_dir()):
        path = db_dir / "subgraphs.json"
        if not path.exists():
            continue
        for sub in json.loads(path.read_text(encoding="utf-8")):
            fls = sub.get("formal_language_entities", [])
            if len(fls) <= 1:
                continue
            ids = {item["id"] for item in fls}
            edges = [
                (e["startId"], e["endId"])
                for e in sub.get("depends_on_edges", [])
                if e["startId"] in ids and e["endId"] in ids and e["startId"] != e["endId"]
            ]
            adj = {node: set() for node in ids}
            for a, b in edges:
                adj[a].add(b)
                adj[b].add(a)
            seen = set()
            components = 0
            for node in ids:
                if node in seen:
                    continue
                components += 1
                stack = [node]
                seen.add(node)
                while stack:
                    cur = stack.pop()
                    for nxt in adj[cur]:
                        if nxt not in seen:
                            seen.add(nxt)
                            stack.append(nxt)
            n = len(ids)
            m = len(edges)
            connected = components == 1
            max_degree = max((len(adj[x]) for x in ids), default=0)
            if m == 0:
                category = "no_internal_dependencies"
            elif not connected:
                category = "disconnected_with_dependencies"
            elif m == n - 1 and max_degree <= 2:
                category = "dependency_chain"
            elif m == n - 1:
                category = "dependency_tree_or_star"
            else:
                category = "connected_dense_or_cyclic"
            nl = sub["natural_language_entity"]["properties"]
            records.append(
                {
                    "source_database": db_dir.name,
                    "nl_id": nl.get("id"),
                    "n_fl": n,
                    "n_edges": m,
                    "components": components,
                    "category": category,
                }
            )
    df = pd.DataFrame(records)
    summary = {
        "n_multi_groups": int(len(df)),
        "category_counts": {k: int(v) for k, v in df["category"].value_counts().items()},
        "groups_with_any_internal_dependency": int((df["n_edges"] > 0).sum()),
        "groups_weakly_connected": int((df["components"] == 1).sum()),
        "median_internal_edge_count": float(df["n_edges"].median()),
        "by_database": {
            db: {
                "groups": int(len(g)),
                "with_dependency": int((g["n_edges"] > 0).sum()),
                "categories": {k: int(v) for k, v in g["category"].value_counts().items()},
            }
            for db, g in df.groupby("source_database")
        },
    }
    return summary, df


def variation_table(df: pd.DataFrame, features: list[str]) -> list[dict]:
    rows = []
    for feature in features:
        x = df[feature].astype(float)
        total_ss = float(((x - x.mean()) ** 2).sum())
        group_mean = df.groupby("group_id")[feature].transform("mean")
        between_ss = float(((group_mean - x.mean()) ** 2).sum())
        group_nunique = df.groupby("group_id")[feature].nunique(dropna=False)
        rows.append(
            {
                "feature": feature,
                "between_group_variance_fraction": between_ss / total_ss if total_ss else None,
                "groups_with_within_variation": int((group_nunique > 1).sum()),
                "multi_groups": int(len(group_nunique)),
            }
        )
    return rows


def correlation_pairs(df: pd.DataFrame, features: list[str], threshold=0.9) -> list[dict]:
    corr = df[features].corr(method="spearman")
    result = []
    for a, b in combinations(features, 2):
        value = float(corr.loc[a, b])
        if abs(value) >= threshold:
            result.append({"a": a, "b": b, "spearman": value})
    return sorted(result, key=lambda item: -abs(item["spearman"]))


def standardized_rank_and_condition(df: pd.DataFrame, features: list[str]) -> tuple[int, float]:
    x = StandardScaler().fit_transform(df[features].astype(float))
    rank = int(np.linalg.matrix_rank(x))
    singular = np.linalg.svd(x, compute_uv=False)
    condition = float(singular[0] / singular[-1]) if singular[-1] > 1e-12 else math.inf
    return rank, condition


def top_set(group: pd.DataFrame, column: str) -> set[str]:
    maximum = group[column].max()
    return set(group.loc[np.isclose(group[column], maximum), "instance_id"])


def informalizer_agreement(rules: pd.DataFrame, llm: pd.DataFrame) -> dict:
    llm_cols = llm[["instance_id", "c_NL_to_FL", "c_FL_to_NL", "sum_text", "absdiff_text"]].rename(
        columns={c: f"{c}_llm" for c in ["c_NL_to_FL", "c_FL_to_NL", "sum_text", "absdiff_text"]}
    )
    both = rules.merge(llm_cols, on="instance_id", validate="one_to_one")
    multi = both[both["nl_indeg"] > 1].copy()
    correlations = {}
    for col in ["c_NL_to_FL", "c_FL_to_NL", "sum_text", "absdiff_text"]:
        correlations[col] = {
            "all_spearman": float(spearmanr(both[col], both[f"{col}_llm"]).statistic),
            "multi_spearman": float(spearmanr(multi[col], multi[f"{col}_llm"]).statistic),
        }
    top_agreement = {}
    for col in ["c_NL_to_FL", "c_FL_to_NL", "sum_text"]:
        agreements = []
        rank_corrs = []
        for _, group in multi.groupby("group_id"):
            agreements.append(bool(top_set(group, col) & top_set(group, f"{col}_llm")))
            if group[col].nunique() > 1 and group[f"{col}_llm"].nunique() > 1:
                rho = spearmanr(group[col], group[f"{col}_llm"]).statistic
                if not np.isnan(rho):
                    rank_corrs.append(float(rho))
        top_agreement[col] = {
            "tie_aware_top_candidate_agreement": float(np.mean(agreements)),
            "mean_within_group_spearman": float(np.mean(rank_corrs)) if rank_corrs else None,
            "rankable_groups": len(rank_corrs),
        }
    return {"correlations": correlations, "within_multi_group": top_agreement}


def relative_rank_features(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    ranked = pd.DataFrame(index=df.index)
    for col in features:
        rank = df.groupby("group_id")[col].rank(method="average", pct=True)
        tie_count = df.groupby("group_id")[col].transform("nunique")
        ranked[f"rel_{col}"] = np.where(tie_count > 1, rank - 0.5, 0.0)
    return ranked


def kmeans_audit(x: pd.DataFrame, metadata: pd.DataFrame, k_values=range(2, 9)) -> list[dict]:
    x = x.loc[:, x.nunique() > 1].astype(float)
    z = StandardScaler().fit_transform(x)
    result = []
    for k in k_values:
        seed_labels = [KMeans(n_clusters=k, n_init=20, random_state=s).fit_predict(z) for s in range(10)]
        base = seed_labels[0]
        stability = np.mean([adjusted_rand_score(base, labels) for labels in seed_labels[1:]])
        result.append(
            {
                "k": k,
                "silhouette": float(silhouette_score(z, base)),
                "seed_stability_ari": float(stability),
                "nmi_source_database": float(
                    normalized_mutual_info_score(metadata["source_database"], base)
                ),
                "nmi_group_size": float(normalized_mutual_info_score(metadata["nl_indeg"], base)),
            }
        )
    return result


def project_predictability(df: pd.DataFrame, features: list[str]) -> dict:
    x = df[features].astype(float)
    y = df["source_database"].astype(str)
    group_counts = df.drop_duplicates("group_id").groupby("source_database").size()
    n_splits = int(min(5, group_counts.min()))
    if n_splits < 2:
        return {"error": "insufficient groups per project"}
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, class_weight="balanced", random_state=0),
    )
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
    pred = cross_val_predict(model, x, y, groups=df["group_id"], cv=cv)
    majority = float(y.value_counts(normalize=True).max())
    return {
        "n_splits": n_splits,
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "ordinary_accuracy": float(np.mean(pred == y)),
        "majority_baseline_accuracy": majority,
        "group_counts_by_project": {k: int(v) for k, v in group_counts.items()},
    }


def make_plot(summary: dict, topology: pd.DataFrame, rules: pd.DataFrame, llm: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    group_sizes = rules.drop_duplicates("group_id")["nl_indeg"].value_counts().sort_index()
    axes[0, 0].bar(group_sizes.index.astype(str), group_sizes.values, color="#336699")
    axes[0, 0].set_title("NL group-size distribution")
    axes[0, 0].set_xlabel("FL candidates per NL")
    axes[0, 0].set_ylabel("NL groups")

    topo_counts = topology["category"].value_counts()
    axes[0, 1].barh(topo_counts.index, topo_counts.values, color="#6b8e23")
    axes[0, 1].set_title("Topology of 90 multi-FL groups")
    axes[0, 1].set_xlabel("groups")

    llm_sum = llm[["instance_id", "sum_text"]].rename(columns={"sum_text": "sum_text_llm"})
    both = rules.merge(llm_sum, on="instance_id")
    multi = both[both["nl_indeg"] > 1]
    axes[1, 0].scatter(multi["sum_text"], multi["sum_text_llm"], s=18, alpha=0.65)
    axes[1, 0].set_title("Rules vs LLM informalization: overlap score")
    axes[1, 0].set_xlabel("rules sum_text")
    axes[1, 0].set_ylabel("LLM sum_text")

    for name, color in [("current_metrics", "#aa3377"), ("pair_only", "#228833"), ("within_group_relative", "#4477aa")]:
        rows = summary["cluster_audit"][name]
        axes[1, 1].plot([r["k"] for r in rows], [r["silhouette"] for r in rows], marker="o", label=name, color=color)
    axes[1, 1].set_title("Unsupervised separation on multi-FL pairs")
    axes[1, 1].set_xlabel("k")
    axes[1, 1].set_ylabel("silhouette")
    axes[1, 1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT / "audit_plots.png", dpi=170)
    plt.close(fig)


def main() -> None:
    rules, llm, pairs = load()
    multi = rules[rules["nl_indeg"] > 1].copy()
    topology, topology_df = topology_summary()

    group_sizes = rules.drop_duplicates("group_id")["nl_indeg"].value_counts().sort_index()
    per_db = {}
    for db, group in rules.groupby("source_database"):
        unique_groups = group.drop_duplicates("group_id")
        per_db[db] = {
            "pairs": int(len(group)),
            "nl_groups": int(group["group_id"].nunique()),
            "multi_pairs": int((group["nl_indeg"] > 1).sum()),
            "multi_groups": int((unique_groups["nl_indeg"] > 1).sum()),
        }

    rank, condition = standardized_rank_and_condition(rules, METRIC_FEATURES)
    extended_pair_features = PAIR_FEATURES + [
        "lean_ast_nodes",
        "lean_ast_depth",
        "lean_binders",
        "lean_foralls",
        "lean_exists",
        "lean_logic_connectives",
        "lean_relations",
        "lean_distinct_globals",
    ]
    relative = relative_rank_features(multi, extended_pair_features)

    cluster_audit = {
        "current_metrics": kmeans_audit(multi[METRIC_FEATURES], multi),
        "pair_only": kmeans_audit(multi[PAIR_FEATURES], multi),
        "within_group_relative": kmeans_audit(relative, multi),
    }

    duplicate_pair_count = len(rules) - rules[["nl_id", "fl_id"]].drop_duplicates().shape[0]
    fl_multiuse = rules.groupby("fl_id")["group_id"].nunique()
    summary = {
        "data": {
            "pairs": int(len(rules)),
            "distinct_nl_groups": int(rules["group_id"].nunique()),
            "distinct_fl": int(rules["fl_id"].nunique()),
            "single_pair_rows": int((rules["nl_indeg"] == 1).sum()),
            "multi_pair_rows": int(len(multi)),
            "multi_nl_groups": int(multi["group_id"].nunique()),
            "group_size_distribution": {str(int(k)): int(v) for k, v in group_sizes.items()},
            "per_database": per_db,
        },
        "integrity": {
            "duplicate_instance_ids": int(rules["instance_id"].duplicated().sum()),
            "duplicate_nl_fl_pairs_ignoring_database": int(duplicate_pair_count),
            "rows_where_nl_indeg_differs_from_fl_group_size": int((rules["nl_indeg"] != rules["fl_group_size"]).sum()),
            "fl_nodes_used_by_multiple_nl_groups": int((fl_multiuse > 1).sum()),
            "fl_indeg_distribution": {str(int(k)): int(v) for k, v in rules["fl_indeg"].value_counts().sort_index().items()},
        },
        "topology": topology,
        "feature_audit": {
            "metric_matrix_columns": len(METRIC_FEATURES),
            "standardized_matrix_rank": rank,
            "condition_number": condition if math.isfinite(condition) else "infinite",
            "high_spearman_pairs": correlation_pairs(rules, METRIC_FEATURES),
            "within_multi_group_variation": variation_table(
                multi, METRIC_FEATURES + ["fl_dependency_indegree", "fl_dependency_outdegree"]
            ),
            "lean_structure_variation": variation_table(multi, extended_pair_features[7:]),
        },
        "informalizer_agreement": informalizer_agreement(rules, llm),
        "project_predictability": {
            "all_current_metrics": project_predictability(rules, METRIC_FEATURES),
            "all_pair_features": project_predictability(rules, PAIR_FEATURES),
            "multi_current_metrics": project_predictability(multi, METRIC_FEATURES),
            "multi_pair_features": project_predictability(multi, PAIR_FEATURES),
        },
        "cluster_audit": cluster_audit,
    }

    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    topology_df.to_csv(OUT / "multi_group_topologies.csv", index=False)
    make_plot(summary, topology_df, rules, llm)

    best = {
        name: max(rows, key=lambda row: row["silhouette"])
        for name, rows in cluster_audit.items()
    }
    lines = [
        "# Pair-level data audit",
        "",
        f"- {len(rules)} exported edges across {rules['group_id'].nunique()} NL groups and {rules['fl_id'].nunique()} FL nodes.",
        f"- Hard regime: {len(multi)} edges in {multi['group_id'].nunique()} multi-FL NL groups; {int((rules['nl_indeg'] == 1).sum())} rows are one-to-one.",
        f"- Multi-group dependency topology: {topology['category_counts']}.",
        f"- Current 14-column metric matrix rank: {rank}; condition number: {summary['feature_audit']['condition_number']}.",
        f"- Tie-aware rules-vs-LLM top-candidate agreement by `sum_text`: {summary['informalizer_agreement']['within_multi_group']['sum_text']['tie_aware_top_candidate_agreement']:.1%}.",
        f"- Project prediction from current metrics (group-held-out balanced accuracy): {summary['project_predictability']['all_current_metrics']['balanced_accuracy']:.1%}.",
        "",
        "Best silhouette by representation (descriptive only, not semantic validation):",
        "",
    ]
    for name, row in best.items():
        lines.append(
            f"- {name}: k={row['k']}, silhouette={row['silhouette']:.3f}, "
            f"seed ARI={row['seed_stability_ari']:.3f}, project NMI={row['nmi_source_database']:.3f}."
        )
    (OUT / "audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"outputs": ["audit_summary.json", "multi_group_topologies.csv", "audit_plots.png", "audit_report.md"], "headline": lines[2:8]}, indent=2))


if __name__ == "__main__":
    main()
