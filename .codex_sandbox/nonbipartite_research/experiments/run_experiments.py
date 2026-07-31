"""Sandboxed low-data metric-learning experiments for NL--FL pair cases.

Reads the repository exports but writes only beside this file.  The experiment
has four parts:

1. build a deduplicated multi-view representation for all pairs;
2. audit unsupervised cluster stability on the 237 hard pairs;
3. compare regularized low-data metrics on the 42 legacy triplets; and
4. select a diverse, uncertainty-aware queue of behavioral constraints.
"""

from __future__ import annotations

import json
import math
import os
import re
import warnings
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from metric_learn import ITML, SCML
from scipy.optimize import minimize
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="The number of bases with nonzero weight.*")


HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
EXPORT = ROOT / "formalizes_multi_export"
LABELS = ROOT / "formalizes_labels"
AUDIT = ROOT / ".codex_sandbox" / "nonbipartite_research"
RNG_SEED = 20260723
np.random.seed(RNG_SEED)

SCAFFOLD_RE = re.compile(
    r"\\begin\{[^}]*\}(?:\[[^\]]*\])?"
    r"|\\end\{[^}]*\}"
    r"|\\label\{[^}]*\}"
    r"|\\lean\{[^}]*\}"
    r"|\\uses\{[^}]*\}"
    r"|\\leanok\b"
)


def compact(text: str | None, limit: int = 300) -> str:
    value = re.sub(r"\s+", " ", text or "").strip()
    return value if len(value) <= limit else value[: limit - 4] + " ..."


def ast_stats(raw: str | None) -> dict[str, float]:
    names = [
        "ast_nodes",
        "ast_depth",
        "ast_binders",
        "ast_foralls",
        "ast_exists",
        "ast_logic",
        "ast_relations",
        "ast_globals",
    ]
    result = {name: 0.0 for name in names}
    if not raw:
        return result
    try:
        root = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return result
    globals_: set[str] = set()
    logic_ops = {"∧", "∨", "→", "↔", "¬"}
    relation_ops = {"=", "≠", "<", "≤", ">", "≥", "∈", "⊆"}

    def visit(node, depth=1):
        if isinstance(node, dict):
            result["ast_nodes"] += 1
            result["ast_depth"] = max(result["ast_depth"], depth)
            if node.get("type") == "binder":
                result["ast_binders"] += 1
                if node.get("kind") == "forall":
                    result["ast_foralls"] += 1
            if node.get("name") == "Exists":
                result["ast_exists"] += 1
            if node.get("op") in logic_ops:
                result["ast_logic"] += 1
            if node.get("op") in relation_ops:
                result["ast_relations"] += 1
            if node.get("type") == "global" and node.get("name"):
                globals_.add(str(node["name"]))
            for value in node.values():
                visit(value, depth + 1)
        elif isinstance(node, list):
            for value in node:
                visit(value, depth + 1)

    visit(root)
    result["ast_globals"] = float(len(globals_))
    return result


def nl_stats(text: str) -> dict[str, float]:
    return {
        "nl_words_log": math.log1p(len(re.findall(r"[A-Za-z]+", text))),
        "nl_math_spans_log": math.log1p(len(re.findall(r"\$[^$]*\$|\\\([^)]*\\\)", text))),
        "nl_coord_log": math.log1p(
            len(re.findall(r"\b(?:and|or|moreover|equivalently|respectively|furthermore)\b", text, re.I))
        ),
        "nl_case_log": math.log1p(len(re.findall(r"\b(?:case|cases|either|otherwise|conversely)\b", text, re.I))),
    }


def row_cosine(a, b) -> np.ndarray:
    return np.asarray(a.multiply(b).sum(axis=1)).ravel()


def relative_columns(df: pd.DataFrame, source_columns: list[str]) -> list[str]:
    made = []
    for column in source_columns:
        rank_name = f"rel_rank__{column}"
        z_name = f"rel_z__{column}"
        ranks = df.groupby("group_id")[column].rank(method="average", pct=True)
        unique = df.groupby("group_id")[column].transform("nunique")
        means = df.groupby("group_id")[column].transform("mean")
        stds = df.groupby("group_id")[column].transform("std").replace(0, np.nan)
        df[rank_name] = np.where(unique > 1, ranks - 0.5, 0.0)
        df[z_name] = ((df[column] - means) / stds).fillna(0.0).clip(-3, 3)
        made.extend([rank_name, z_name])
    return made


def load_feature_table() -> tuple[pd.DataFrame, dict[str, list[str]]]:
    rules = pd.read_csv(EXPORT / "combined_features.csv")
    llm = pd.read_csv(EXPORT / "combined_features_llm.csv").rename(
        columns={
            "c_NL_to_FL": "llm_c_NL_to_FL",
            "c_FL_to_NL": "llm_c_FL_to_NL",
            "sum_text": "llm_sum_text",
            "absdiff_text": "llm_absdiff_text",
            "diff_text": "llm_diff_text",
            "jaccard_text": "llm_jaccard_text",
        }
    )
    llm_keep = [
        "instance_id",
        "llm_c_NL_to_FL",
        "llm_c_FL_to_NL",
        "llm_sum_text",
        "llm_absdiff_text",
        "llm_diff_text",
        "llm_jaccard_text",
    ]
    df = rules.merge(llm[llm_keep], on="instance_id", validate="one_to_one")

    rule_cache = json.loads((EXPORT / "cache" / "informalized_cache.json").read_text(encoding="utf-8"))
    llm_cache = json.loads((EXPORT / "cache" / "informalized_cache_llm.json").read_text(encoding="utf-8"))
    pairs = json.loads((EXPORT / "combined_pairs.json").read_text(encoding="utf-8"))
    metadata = []
    for pair in pairs:
        nl = pair["natural_language_entity"]["properties"]
        fl = pair["formal_language_entity"]["properties"]
        fl_id = fl.get("id")
        nl_text = re.sub(r"\s+", " ", SCAFFOLD_RE.sub(" ", nl.get("content", ""))).strip()
        statement = fl.get("statement") or fl.get("content") or ""
        rule_text = (rule_cache.get(fl_id) or {}).get("text") or ""
        llm_text = (llm_cache.get(fl_id) or {}).get("text") or ""
        metadata.append(
            {
                "instance_id": pair["formalizes_edge"]["id"],
                "source_database": pair["source_database"],
                "nl_id_meta": nl.get("id"),
                "fl_id_meta": fl_id,
                "fl_name": fl.get("name") or "",
                "fl_kind": (fl.get("kind") or "unknown").lower(),
                "nl_subkind": (nl.get("subkind") or nl.get("kind") or "unknown").lower(),
                "nl_text": nl_text,
                "fl_statement": statement,
                "rule_informalization": rule_text,
                "llm_informalization": llm_text,
                "statement_words_log": math.log1p(len(re.findall(r"\w+", statement))),
                **nl_stats(nl_text),
                **ast_stats(fl.get("type_syntax")),
            }
        )
    meta = pd.DataFrame(metadata)
    df = df.merge(meta, on="instance_id", validate="one_to_one")
    if not (df["nl_id"] == df["nl_id_meta"]).all() or not (df["fl_id"] == df["fl_id_meta"]).all():
        raise ValueError("Feature and pair exports disagree on node ids")
    df["group_id"] = df["source_database"] + "::" + df["nl_id"].astype(str)

    topology = pd.read_csv(AUDIT / "multi_group_topologies.csv")
    topology["group_id"] = topology["source_database"] + "::" + topology["nl_id"].astype(str)
    df = df.merge(topology[["group_id", "category"]], on="group_id", how="left")
    df["category"] = df["category"].fillna("singleton")

    documents = (
        df["nl_text"].fillna("").tolist()
        + df["rule_informalization"].fillna("").tolist()
        + df["llm_informalization"].fillna("").tolist()
    )
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=12000, sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=16000, sublinear_tf=True)
    word.fit(documents)
    char.fit(documents)
    nl_word = word.transform(df["nl_text"].fillna(""))
    rule_word = word.transform(df["rule_informalization"].fillna(""))
    llm_word = word.transform(df["llm_informalization"].fillna(""))
    nl_char = char.transform(df["nl_text"].fillna(""))
    rule_char = char.transform(df["rule_informalization"].fillna(""))
    llm_char = char.transform(df["llm_informalization"].fillna(""))
    df["tfidf_word_rule"] = row_cosine(nl_word, rule_word)
    df["tfidf_word_llm"] = row_cosine(nl_word, llm_word)
    df["tfidf_char_rule"] = row_cosine(nl_char, rule_char)
    df["tfidf_char_llm"] = row_cosine(nl_char, llm_char)

    nl_len = df["nl_text"].str.len().clip(lower=1).astype(float)
    rule_len = df["rule_informalization"].str.len().clip(lower=1).astype(float)
    llm_len = df["llm_informalization"].str.len().clip(lower=1).astype(float)
    df["length_logratio_rule"] = np.log(rule_len / nl_len).clip(-5, 5)
    df["length_logratio_llm"] = np.log(llm_len / nl_len).clip(-5, 5)
    df["informalizer_disagreement_sum"] = (df["sum_text"] - df["llm_sum_text"]).abs()
    df["informalizer_disagreement_direction"] = (df["diff_text"] - df["llm_diff_text"]).abs()

    denom = (df["fl_group_size"] - 1).clip(lower=1).astype(float)
    df["dep_in_norm"] = df["fl_dependency_indegree"] / denom
    df["dep_out_norm"] = df["fl_dependency_outdegree"] / denom
    df["fl_dep_total_log"] = np.log1p(df["fl_depcount_total"])
    df["fl_dep_project_log"] = np.log1p(df["fl_depcount_project"])
    df["group_size_log"] = np.log1p(df["fl_group_size"])
    for name in ["ast_nodes", "ast_binders", "ast_foralls", "ast_exists", "ast_logic", "ast_relations", "ast_globals"]:
        df[f"{name}_log"] = np.log1p(df[name])

    kind_values = sorted(str(value) for value in df["fl_kind"].dropna().unique())
    for kind in kind_values:
        df[f"kind__{kind}"] = (df["fl_kind"] == kind).astype(float)
    topo_values = [
        "no_internal_dependencies",
        "dependency_chain",
        "disconnected_with_dependencies",
        "connected_dense_or_cyclic",
        "singleton",
    ]
    for category in topo_values:
        df[f"topology__{category}"] = (df["category"] == category).astype(float)

    graph_abs = [
        "fl_dep_total_log",
        "fl_dep_project_log",
        "dep_in_norm",
        "dep_out_norm",
    ] + [f"kind__{kind}" for kind in kind_values]
    lean_abs = [
        "ast_nodes_log",
        "ast_depth",
        "ast_binders_log",
        "ast_foralls_log",
        "ast_exists_log",
        "ast_logic_log",
        "ast_relations_log",
        "ast_globals_log",
        "statement_words_log",
    ]
    align_abs = [
        "c_NL_to_FL",
        "c_FL_to_NL",
        "llm_c_NL_to_FL",
        "llm_c_FL_to_NL",
        "tfidf_word_rule",
        "tfidf_word_llm",
        "tfidf_char_rule",
        "tfidf_char_llm",
        "length_logratio_rule",
        "length_logratio_llm",
        "informalizer_disagreement_sum",
        "informalizer_disagreement_direction",
    ]
    rel_graph = relative_columns(df, graph_abs[:4])
    rel_lean = relative_columns(df, lean_abs)
    rel_align = relative_columns(df, align_abs)
    context = ["group_size_log", "nl_words_log", "nl_math_spans_log", "nl_coord_log", "nl_case_log"] + [
        f"topology__{value}" for value in topo_values
    ]
    blocks = {
        "graph_abs": graph_abs,
        "lean_abs": lean_abs,
        "align_abs": align_abs,
        "graph_rel": rel_graph,
        "lean_rel": rel_lean,
        "align_rel": rel_align,
        "context": context,
    }
    return df, blocks


def representation_columns(blocks: dict[str, list[str]]) -> dict[str, list[str]]:
    return {
        "alignment_only": blocks["align_abs"] + blocks["align_rel"],
        "graph_lean": blocks["graph_abs"] + blocks["lean_abs"] + blocks["graph_rel"] + blocks["lean_rel"],
        "multiview_relative": blocks["graph_rel"] + blocks["lean_rel"] + blocks["align_rel"],
        "multiview_hybrid": blocks["graph_abs"]
        + blocks["lean_abs"]
        + blocks["align_abs"]
        + blocks["graph_rel"]
        + blocks["lean_rel"]
        + blocks["align_rel"],
        "hybrid_with_context": blocks["graph_abs"]
        + blocks["lean_abs"]
        + blocks["align_abs"]
        + blocks["graph_rel"]
        + blocks["lean_rel"]
        + blocks["align_rel"]
        + blocks["context"],
    }


def equal_block_matrix(df: pd.DataFrame, columns: list[str], blocks: dict[str, list[str]]) -> np.ndarray:
    pieces = []
    selected = set(columns)
    for block_columns in blocks.values():
        cols = [column for column in block_columns if column in selected and df[column].nunique() > 1]
        if not cols:
            continue
        x = StandardScaler().fit_transform(df[cols].astype(float))
        pieces.append(x / math.sqrt(x.shape[1]))
    if not pieces:
        raise ValueError("representation has no varying feature blocks")
    return np.hstack(pieces)


def prediction_strength(x: np.ndarray, metadata: pd.DataFrame, k: int, repeats: int = 20) -> float:
    groups = metadata["group_id"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=repeats, test_size=0.5, random_state=RNG_SEED + k)
    values = []
    for train_idx, test_idx in splitter.split(x, groups=groups):
        train_model = KMeans(n_clusters=k, n_init=30, random_state=RNG_SEED).fit(x[train_idx])
        predicted = train_model.predict(x[test_idx])
        test_labels = KMeans(n_clusters=k, n_init=30, random_state=RNG_SEED + 1).fit_predict(x[test_idx])
        strengths = []
        for cluster in range(k):
            members = np.where(test_labels == cluster)[0]
            if len(members) < 2:
                continue
            pairs = list(combinations(members, 2))
            strengths.append(np.mean([predicted[a] == predicted[b] for a, b in pairs]))
        if strengths:
            values.append(min(strengths))
    return float(np.median(values)) if values else float("nan")


def subsample_stability(x: np.ndarray, metadata: pd.DataFrame, base_labels: np.ndarray, k: int, repeats: int = 20) -> float:
    rng = np.random.default_rng(RNG_SEED + 31 * k)
    unique_groups = metadata["group_id"].unique()
    values = []
    for repeat in range(repeats):
        selected = set(rng.choice(unique_groups, size=max(k + 1, int(0.8 * len(unique_groups))), replace=False))
        idx = np.array([i for i, group in enumerate(metadata["group_id"]) if group in selected])
        labels = KMeans(n_clusters=k, n_init=30, random_state=RNG_SEED + repeat).fit_predict(x[idx])
        values.append(adjusted_rand_score(base_labels[idx], labels))
    return float(np.mean(values))


def cross_project_transfer(x: np.ndarray, metadata: pd.DataFrame, k: int) -> tuple[float, dict[str, float]]:
    values = {}
    projects = metadata["source_database"].unique()
    for project in projects:
        test = np.where(metadata["source_database"].to_numpy() == project)[0]
        train = np.where(metadata["source_database"].to_numpy() != project)[0]
        if len(test) < max(2 * k, k + 2) or len(train) < 2 * k:
            continue
        model = KMeans(n_clusters=k, n_init=40, random_state=RNG_SEED).fit(x[train])
        predicted = model.predict(x[test])
        own = KMeans(n_clusters=k, n_init=40, random_state=RNG_SEED + 1).fit_predict(x[test])
        values[str(project)] = float(adjusted_rand_score(predicted, own))
    return (float(np.median(list(values.values()))) if values else float("nan"), values)


def algorithm_agreement(x: np.ndarray, base: np.ndarray, k: int) -> float:
    alternatives = []
    alternatives.append(GaussianMixture(n_components=k, covariance_type="diag", n_init=10, random_state=RNG_SEED).fit_predict(x))
    alternatives.append(AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x))
    neighbors = min(15, len(x) - 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alternatives.append(
            SpectralClustering(
                n_clusters=k,
                affinity="nearest_neighbors",
                n_neighbors=neighbors,
                assign_labels="kmeans",
                n_init=20,
                random_state=RNG_SEED,
            ).fit_predict(x)
        )
    return float(np.mean([adjusted_rand_score(base, labels) for labels in alternatives]))


def run_clustering(df: pd.DataFrame, blocks: dict[str, list[str]]) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    hard = df[df["fl_group_size"] > 1].reset_index(drop=True)
    representations = representation_columns(blocks)
    matrices = {}
    rows = []
    for rep_name, columns in representations.items():
        x = equal_block_matrix(hard, columns, blocks)
        matrices[rep_name] = x
        for k in range(2, 9):
            base = KMeans(n_clusters=k, n_init=50, random_state=RNG_SEED).fit_predict(x)
            seed_labels = [KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x) for seed in range(8)]
            seed_ari = float(np.mean([adjusted_rand_score(base, labels) for labels in seed_labels]))
            transfer, per_project = cross_project_transfer(x, hard, k)
            group_split = hard.assign(cluster=base).groupby("group_id")["cluster"].nunique()
            rows.append(
                {
                    "representation": rep_name,
                    "k": k,
                    "n_features": x.shape[1],
                    "silhouette": float(silhouette_score(x, base)),
                    "seed_ari": seed_ari,
                    "subsample_ari": subsample_stability(x, hard, base, k),
                    "prediction_strength": prediction_strength(x, hard, k),
                    "algorithm_ari": algorithm_agreement(x, base, k),
                    "cross_project_ari": transfer,
                    "cross_project_detail": json.dumps(per_project, sort_keys=True),
                    "nmi_project": float(normalized_mutual_info_score(hard["source_database"], base)),
                    "nmi_group_size": float(normalized_mutual_info_score(hard["fl_group_size"], base)),
                    "nmi_topology": float(normalized_mutual_info_score(hard["category"], base)),
                    "fraction_groups_split": float((group_split > 1).mean()),
                }
            )
    results = pd.DataFrame(rows)
    results["selection_score"] = (
        0.25 * results["prediction_strength"].fillna(0)
        + 0.20 * results["subsample_ari"]
        + 0.15 * results["seed_ari"]
        + 0.15 * results["algorithm_ari"]
        + 0.10 * results["cross_project_ari"].fillna(0)
        + 0.15 * results["silhouette"].clip(lower=0)
        - 0.08 * results["nmi_project"]
        - 0.05 * results["nmi_group_size"]
    )
    return results, matrices


def consensus_labels(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    labelings = []
    for seed in range(12):
        labelings.append(KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x))
        labelings.append(GaussianMixture(n_components=k, covariance_type="diag", n_init=3, random_state=seed).fit_predict(x))
    labelings.append(AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in range(4):
            labelings.append(
                SpectralClustering(
                    n_clusters=k,
                    affinity="nearest_neighbors",
                    n_neighbors=min(15, len(x) - 1),
                    assign_labels="kmeans",
                    n_init=10,
                    random_state=seed,
                ).fit_predict(x)
            )
    coassoc = np.zeros((len(x), len(x)), dtype=float)
    for labels in labelings:
        coassoc += labels[:, None] == labels[None, :]
    coassoc /= len(labelings)
    consensus = SpectralClustering(
        n_clusters=k,
        affinity="precomputed",
        assign_labels="cluster_qr",
        random_state=RNG_SEED,
    ).fit_predict(coassoc)
    return consensus, coassoc


def cluster_profiles(
    hard: pd.DataFrame,
    x: np.ndarray,
    labels: np.ndarray,
    profile_columns: list[str],
) -> tuple[list[dict], list[dict]]:
    profiles = []
    exemplars = []
    global_mean = x.mean(axis=0)
    profile_columns = [column for column in profile_columns if hard[column].nunique() > 1]
    profile_z = StandardScaler().fit_transform(hard[profile_columns].astype(float))
    raw_summary_columns = [
        column
        for column in [
            "fl_dep_total_log",
            "fl_dep_project_log",
            "dep_in_norm",
            "dep_out_norm",
            "ast_nodes_log",
            "ast_depth",
            "ast_binders_log",
            "ast_foralls_log",
            "ast_exists_log",
            "ast_logic_log",
            "ast_relations_log",
            "ast_globals_log",
        ]
        if column in profile_columns
    ]
    for cluster in sorted(np.unique(labels)):
        idx = np.where(labels == cluster)[0]
        center = x[idx].mean(axis=0)
        mean_z = profile_z[idx].mean(axis=0)
        strongest = sorted(
            zip(profile_columns, mean_z, strict=True), key=lambda item: abs(item[1]), reverse=True
        )[:10]
        medoid_local = int(np.argmin(np.linalg.norm(x[idx] - center, axis=1)))
        medoid = int(idx[medoid_local])
        row = hard.iloc[medoid]
        profiles.append(
            {
                "cluster": int(cluster),
                "n": int(len(idx)),
                "projects": {k: int(v) for k, v in hard.iloc[idx]["source_database"].value_counts().items()},
                "topologies": {k: int(v) for k, v in hard.iloc[idx]["category"].value_counts().items()},
                "group_sizes": {str(int(k)): int(v) for k, v in hard.iloc[idx]["fl_group_size"].value_counts().sort_index().items()},
                "declaration_kinds": {k: int(v) for k, v in hard.iloc[idx]["fl_kind"].value_counts().items()},
                "raw_feature_means": {
                    column: float(hard.iloc[idx][column].mean()) for column in raw_summary_columns
                },
                "strongest_standardized_features": [
                    {"feature": feature, "mean_z": float(value)} for feature, value in strongest
                ],
                "mean_distance_from_global": float(np.linalg.norm(center - global_mean)),
                "medoid_instance_id": row["instance_id"],
            }
        )
        exemplars.append(
            {
                "cluster": int(cluster),
                "instance_id": row["instance_id"],
                "database": row["source_database"],
                "topology": row["category"],
                "nl": compact(row["nl_text"], 650),
                "fl": compact(row["fl_statement"], 650),
            }
        )
    return profiles, exemplars


def load_triplets() -> list[dict]:
    records = []
    with (LABELS / "triplet_labels.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            if item["choice"] == "skip":
                continue
            positive = item["b_instance_id"] if item["choice"] == "B" else item["c_instance_id"]
            negative = item["c_instance_id"] if item["choice"] == "B" else item["b_instance_id"]
            records.append({"anchor": item["anchor_instance_id"], "positive": positive, "negative": negative})
    return records


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def component_triplet_splits(triplets: list[dict], repeats: int = 16) -> list[tuple[np.ndarray, np.ndarray]]:
    uf = UnionFind()
    for item in triplets:
        uf.union(item["anchor"], item["positive"])
        uf.union(item["anchor"], item["negative"])
    by_component = defaultdict(list)
    for i, item in enumerate(triplets):
        by_component[uf.find(item["anchor"])].append(i)
    components = list(by_component.values())
    rng = np.random.default_rng(RNG_SEED)
    splits = []
    for _ in range(repeats * 5):
        rng.shuffle(components)
        target = max(5, int(round(0.2 * len(triplets))))
        test = []
        for component in components:
            if len(test) < target:
                test.extend(component)
        test = np.array(sorted(test), dtype=int)
        train = np.array(sorted(set(range(len(triplets))) - set(test)), dtype=int)
        if len(test) >= 5 and len(train) >= 20:
            key = (tuple(train), tuple(test))
            if key not in {(tuple(a), tuple(b)) for a, b in splits}:
                splits.append((train, test))
        if len(splits) >= repeats:
            break
    return splits


def triplet_array(triplets: list[dict], indices: np.ndarray, id_to_row: dict[str, int], x: np.ndarray) -> np.ndarray:
    return np.array(
        [[x[id_to_row[triplets[i][key]]] for key in ["anchor", "positive", "negative"]] for i in indices],
        dtype=float,
    )


def satisfaction_from_transform(transform, triplets: np.ndarray) -> tuple[float, float]:
    n, _, d = triplets.shape
    embedded = transform(triplets.reshape(-1, d)).reshape(n, 3, -1)
    d_pos = np.linalg.norm(embedded[:, 0] - embedded[:, 1], axis=1)
    d_neg = np.linalg.norm(embedded[:, 0] - embedded[:, 2], axis=1)
    margin = d_neg - d_pos
    return float(np.mean(margin > 0)), float(np.mean(margin))


def satisfaction_mahalanobis(metric: np.ndarray, triplets: np.ndarray) -> tuple[float, float]:
    pos = triplets[:, 0] - triplets[:, 1]
    neg = triplets[:, 0] - triplets[:, 2]
    d_pos = np.sqrt(np.maximum(0, np.einsum("ni,ij,nj->n", pos, metric, pos)))
    d_neg = np.sqrt(np.maximum(0, np.einsum("ni,ij,nj->n", neg, metric, neg)))
    margin = d_neg - d_pos
    return float(np.mean(margin > 0)), float(np.mean(margin))


def fit_diagonal_metric(train: np.ndarray, regularization: float = 0.5) -> np.ndarray:
    pos_sq = (train[:, 0] - train[:, 1]) ** 2
    neg_sq = (train[:, 0] - train[:, 2]) ** 2
    delta = pos_sq - neg_sq

    def objective(theta):
        weights = np.exp(np.clip(theta, -8, 8))
        logits = 1.0 + delta @ weights
        loss = np.logaddexp(0, logits).mean()
        penalty = regularization * np.mean(theta**2)
        return loss + penalty

    result = minimize(objective, np.zeros(train.shape[2]), method="L-BFGS-B", options={"maxiter": 500})
    return np.exp(np.clip(result.x, -8, 8))


def run_metric_learning(df: pd.DataFrame, blocks: dict[str, list[str]]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    triplets = load_triplets()
    id_to_row = {instance_id: i for i, instance_id in enumerate(df["instance_id"])}
    splits = component_triplet_splits(triplets)
    representations = {
        "legacy_reduced": [
            "nl_indeg",
            "fl_indeg",
            "nl_depcount_pct",
            "fl_dep_total_log",
            "fl_depcount_project_pct",
            "c_NL_to_FL",
            "c_FL_to_NL",
            "llm_c_NL_to_FL",
            "llm_c_FL_to_NL",
            "dep_in_norm",
            "dep_out_norm",
        ],
        "multiview_hybrid": representation_columns(blocks)["multiview_hybrid"],
    }
    rows = []
    for rep_name, columns in representations.items():
        columns = [column for column in columns if df[column].nunique() > 1]
        raw = df[columns].astype(float).to_numpy()
        for split_index, (train_idx, test_idx) in enumerate(splits):
            train_ids = {
                triplets[i][key]
                for i in train_idx
                for key in ["anchor", "positive", "negative"]
            }
            train_rows = [id_to_row[item] for item in sorted(train_ids)]
            scaler = StandardScaler().fit(raw[train_rows])
            x = scaler.transform(raw)
            train = triplet_array(triplets, train_idx, id_to_row, x)
            test = triplet_array(triplets, test_idx, id_to_row, x)

            n_components = min(12, len(train_rows) - 1, x.shape[1])
            pca = PCA(n_components=n_components, random_state=RNG_SEED).fit(x[train_rows])
            x_pca = pca.transform(x)
            train_pca = triplet_array(triplets, train_idx, id_to_row, x_pca)
            test_pca = triplet_array(triplets, test_idx, id_to_row, x_pca)

            accuracy, margin = satisfaction_from_transform(lambda z: z, test)
            rows.append({"representation": rep_name, "split": split_index, "method": "euclidean", "accuracy": accuracy, "margin": margin})

            shrinkage = LedoitWolf().fit(x[train_rows]).precision_
            accuracy, margin = satisfaction_mahalanobis(shrinkage, test)
            rows.append({"representation": rep_name, "split": split_index, "method": "shrinkage_mahalanobis", "accuracy": accuracy, "margin": margin})

            weights = fit_diagonal_metric(train)
            accuracy, margin = satisfaction_mahalanobis(np.diag(weights), test)
            rows.append({"representation": rep_name, "split": split_index, "method": "regularized_diagonal", "accuracy": accuracy, "margin": margin})

            pairs = np.concatenate([train[:, [0, 1]], train[:, [0, 2]]], axis=0)
            pair_labels = np.concatenate([np.ones(len(train)), -np.ones(len(train))])
            try:
                itml = ITML(prior="identity", max_iter=1000, random_state=RNG_SEED + split_index)
                itml.fit(pairs, pair_labels)
                accuracy, margin = satisfaction_from_transform(itml.transform, test)
                rows.append({"representation": rep_name, "split": split_index, "method": "ITML", "accuracy": accuracy, "margin": margin})
            except Exception as exc:
                rows.append({"representation": rep_name, "split": split_index, "method": "ITML", "accuracy": np.nan, "margin": np.nan, "error": str(exc)})

            try:
                scml = SCML(
                    n_basis=min(30, len(train)),
                    max_iter=2500,
                    batch_size=min(10, len(train)),
                    random_state=RNG_SEED + split_index,
                ).fit(train)
                accuracy, margin = satisfaction_from_transform(scml.transform, test)
                rows.append({"representation": rep_name, "split": split_index, "method": "SCML_bounded_basis", "accuracy": accuracy, "margin": margin})
            except Exception as exc:
                rows.append(
                    {
                        "representation": rep_name,
                        "split": split_index,
                        "method": "SCML_bounded_basis",
                        "accuracy": np.nan,
                        "margin": np.nan,
                        "error": str(exc),
                    }
                )

            accuracy, margin = satisfaction_from_transform(lambda z: z, test_pca)
            rows.append(
                {
                    "representation": rep_name,
                    "split": split_index,
                    "method": f"euclidean_PCA{n_components}",
                    "accuracy": accuracy,
                    "margin": margin,
                }
            )
            try:
                itml_pca = ITML(prior="identity", max_iter=1000, random_state=RNG_SEED + split_index)
                pca_pairs = np.concatenate([train_pca[:, [0, 1]], train_pca[:, [0, 2]]], axis=0)
                itml_pca.fit(pca_pairs, pair_labels)
                accuracy, margin = satisfaction_from_transform(itml_pca.transform, test_pca)
                rows.append(
                    {
                        "representation": rep_name,
                        "split": split_index,
                        "method": f"ITML_PCA{n_components}",
                        "accuracy": accuracy,
                        "margin": margin,
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "representation": rep_name,
                        "split": split_index,
                        "method": f"ITML_PCA{n_components}",
                        "accuracy": np.nan,
                        "margin": np.nan,
                        "error": str(exc),
                    }
                )
            try:
                scml_pca = SCML(
                    n_basis=min(30, len(train_pca)),
                    max_iter=2500,
                    batch_size=min(10, len(train_pca)),
                    random_state=RNG_SEED + split_index,
                ).fit(train_pca)
                accuracy, margin = satisfaction_from_transform(scml_pca.transform, test_pca)
                rows.append(
                    {
                        "representation": rep_name,
                        "split": split_index,
                        "method": f"SCML_PCA{n_components}",
                        "accuracy": accuracy,
                        "margin": margin,
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "representation": rep_name,
                        "split": split_index,
                        "method": f"SCML_PCA{n_components}",
                        "accuracy": np.nan,
                        "margin": np.nan,
                        "error": str(exc),
                    }
                )
    raw_results = pd.DataFrame(rows)
    aggregate = (
        raw_results.groupby(["representation", "method"], as_index=False)
        .agg(
            mean_accuracy=("accuracy", "mean"),
            std_accuracy=("accuracy", "std"),
            mean_margin=("margin", "mean"),
            successful_splits=("accuracy", "count"),
        )
        .sort_values(["representation", "mean_accuracy"], ascending=[True, False])
    )
    component_info = {
        "usable_triplets": len(triplets),
        "component_disjoint_splits": len(splits),
        "unique_instances": len({value for item in triplets for value in item.values()}),
        "train_size_range": [int(min(len(x[0]) for x in splits)), int(max(len(x[0]) for x in splits))] if splits else [],
        "test_size_range": [int(min(len(x[1]) for x in splits)), int(max(len(x[1]) for x in splits))] if splits else [],
    }
    return raw_results, aggregate, component_info


def greedy_select(candidates: list[dict], n: int, max_uses: int = 2) -> list[dict]:
    selected = []
    uses = Counter()
    group_pairs = set()
    for candidate in sorted(candidates, key=lambda item: item["selection_score"], reverse=True):
        a, b = candidate["a_index"], candidate["b_index"]
        gp = tuple(sorted([candidate["a_group_id"], candidate["b_group_id"]]))
        if uses[a] >= max_uses or uses[b] >= max_uses or gp in group_pairs:
            continue
        selected.append(candidate)
        uses[a] += 1
        uses[b] += 1
        group_pairs.add(gp)
        if len(selected) >= n:
            break
    return selected


def active_queue(hard: pd.DataFrame, x: np.ndarray, coassoc: np.ndarray, n_each: int = 20) -> pd.DataFrame:
    distances = squareform(pdist(x))
    upper = distances[np.triu_indices(len(hard), 1)]
    scale = float(np.median(upper[upper > 0]))
    candidates = {"likely_same": [], "boundary_uncertain": [], "likely_different": []}
    for a, b in combinations(range(len(hard)), 2):
        ra, rb = hard.iloc[a], hard.iloc[b]
        if ra["group_id"] == rb["group_id"]:
            continue
        cross_project = int(ra["source_database"] != rb["source_database"])
        topology_match = int(ra["category"] == rb["category"])
        normalized_distance = float(distances[a, b] / max(scale, 1e-9))
        association = float(coassoc[a, b])
        common = {
            "a_index": a,
            "b_index": b,
            "a_group_id": ra["group_id"],
            "b_group_id": rb["group_id"],
            "coassociation": association,
            "normalized_distance": normalized_distance,
            "cross_project": cross_project,
            "topology_match": topology_match,
        }
        same_score = 2.0 * association - 0.35 * normalized_distance + 0.35 * cross_project + 0.2 * topology_match
        boundary_score = 1.0 - 2.0 * abs(association - 0.5) - 0.15 * abs(normalized_distance - 1.0) + 0.4 * cross_project
        different_score = 2.0 * (1.0 - association) - 0.25 * abs(normalized_distance - 1.0) + 0.35 * cross_project
        candidates["likely_same"].append(common | {"acquisition_type": "likely_same", "selection_score": same_score})
        candidates["boundary_uncertain"].append(
            common | {"acquisition_type": "boundary_uncertain", "selection_score": boundary_score}
        )
        candidates["likely_different"].append(
            common | {"acquisition_type": "likely_different", "selection_score": different_score}
        )
    selected = []
    for acquisition_type in ["likely_same", "boundary_uncertain", "likely_different"]:
        selected.extend(greedy_select(candidates[acquisition_type], n_each))
    rows = []
    for queue_id, item in enumerate(selected, start=1):
        a, b = hard.iloc[item["a_index"]], hard.iloc[item["b_index"]]
        rows.append(
            {
                "queue_id": queue_id,
                "acquisition_type": item["acquisition_type"],
                "human_label": "",
                "notes": "",
                "coassociation": item["coassociation"],
                "normalized_distance": item["normalized_distance"],
                "a_instance_id": a["instance_id"],
                "a_database": a["source_database"],
                "a_topology": a["category"],
                "a_nl": compact(a["nl_text"], 500),
                "a_fl": compact(a["fl_statement"], 500),
                "b_instance_id": b["instance_id"],
                "b_database": b["source_database"],
                "b_topology": b["category"],
                "b_nl": compact(b["nl_text"], 500),
                "b_fl": compact(b["fl_statement"], 500),
            }
        )
    return pd.DataFrame(rows)


def write_queue_markdown(queue: pd.DataFrame) -> None:
    lines = [
        "# Active behavioral-constraint queue",
        "",
        "Label each item `same`, `different`, or `uncertain` in the CSV. The question is whether the two NL--FL pairs require the same resolution behavior, not whether their mathematics is topically similar. Acquisition types are model proposals, not labels.",
        "",
    ]
    for _, row in queue.iterrows():
        lines.extend(
            [
                f"## {int(row['queue_id'])}. {row['acquisition_type']}",
                "",
                f"A ({row['a_database']}, {row['a_topology']}): **NL** {row['a_nl']}  ",
                f"**FL** `{row['a_fl']}`",
                "",
                f"B ({row['b_database']}, {row['b_topology']}): **NL** {row['b_nl']}  ",
                f"**FL** `{row['b_fl']}`",
                "",
                "Label: ________",
                "",
            ]
        )
    (HERE / "active_constraint_queue.md").write_text("\n".join(lines), encoding="utf-8")


def save_plots(
    hard: pd.DataFrame,
    x: np.ndarray,
    labels: np.ndarray,
    clustering: pd.DataFrame,
    metric_aggregate: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    scatter = axes[0].scatter(
        clustering["nmi_project"],
        clustering["prediction_strength"],
        c=clustering["silhouette"],
        s=45 + 160 * clustering["subsample_ari"].clip(lower=0),
        cmap="viridis",
        alpha=0.8,
        edgecolor="black",
        linewidth=0.3,
    )
    axes[0].set_xlabel("project NMI (lower is better)")
    axes[0].set_ylabel("prediction strength (higher is better)")
    axes[0].set_title("Candidate clusterings\nsize = subsample stability; color = silhouette")
    fig.colorbar(scatter, ax=axes[0], label="silhouette")

    pivot = metric_aggregate.pivot(index="method", columns="representation", values="mean_accuracy")
    pivot.plot(kind="bar", ax=axes[1], ylim=(0, 1), color=["#4477aa", "#cc6677"])
    axes[1].axhline(0.5, color="gray", linestyle="--", linewidth=1)
    axes[1].set_ylabel("mean held-out triplet satisfaction")
    axes[1].set_title("Component-disjoint legacy-constraint benchmark")
    axes[1].legend(title="representation", fontsize=8)
    axes[1].tick_params(axis="x", labelrotation=30)
    fig.tight_layout()
    fig.savefig(HERE / "experiment_summary.png", dpi=180)
    plt.close(fig)

    pca = PCA(n_components=2, random_state=RNG_SEED).fit_transform(x)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].scatter(pca[:, 0], pca[:, 1], c=labels, cmap="tab10", s=35, edgecolor="black", linewidth=0.2)
    axes[0].set_title("Selected consensus clusters")
    for project, group in hard.assign(px=pca[:, 0], py=pca[:, 1]).groupby("source_database"):
        axes[1].scatter(group["px"], group["py"], label=project, s=30, alpha=0.75)
    axes[1].set_title("Same representation, colored by project")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")
    fig.tight_layout()
    fig.savefig(HERE / "selected_embedding.png", dpi=180)
    plt.close(fig)


def write_report(
    df: pd.DataFrame,
    hard: pd.DataFrame,
    blocks: dict[str, list[str]],
    clustering: pd.DataFrame,
    selected: pd.Series,
    profiles: list[dict],
    exemplars: list[dict],
    metric_aggregate: pd.DataFrame,
    component_info: dict,
    queue: pd.DataFrame,
    role_structure: dict,
) -> None:
    best_metric = metric_aggregate.sort_values("mean_accuracy", ascending=False).iloc[0]
    lines = [
        "# Low-data metric-learning experiment report",
        "",
        "## Run summary",
        "",
        f"- Built {sum(len(v) for v in blocks.values())} audited feature columns in seven blocks for {len(df)} pairs.",
        f"- Unsupervised experiments used the {len(hard)} hard pairs in {hard['group_id'].nunique()} NL groups.",
        f"- Evaluated {len(clustering)} representation/k combinations with group subsampling, prediction strength, cross-algorithm agreement, and project transfer.",
        f"- Legacy metric learning used {component_info['usable_triplets']} usable triplets and {component_info['component_disjoint_splits']} component-disjoint repeated splits.",
        f"- Generated {len(queue)} active constraints: "
        f"{ {str(k): int(v) for k, v in queue['acquisition_type'].value_counts().items()} }.",
        "",
        "## Selected unsupervised candidate",
        "",
        f"Representation `{selected['representation']}`, k={int(selected['k'])}, selected by a preregistered descriptive score.",
        "",
        f"- silhouette: {selected['silhouette']:.3f}",
        f"- prediction strength: {selected['prediction_strength']:.3f}",
        f"- group-subsample ARI: {selected['subsample_ari']:.3f}",
        f"- cross-algorithm ARI: {selected['algorithm_ari']:.3f}",
        f"- leave-one-project clustering ARI: {selected['cross_project_ari']:.3f}",
        f"- project NMI: {selected['nmi_project']:.3f}",
        f"- group-size NMI: {selected['nmi_group_size']:.3f}",
        f"- topology NMI: {selected['nmi_topology']:.3f}",
        "",
        "These are structural diagnostics, not semantic validation. A stable cluster becomes a research case only after behavioral constraints or outcome labels confirm it.",
        "",
        "Within-group role structure:",
        "",
        f"- higher-relative-signal cluster: {role_structure['higher_relative_signal_cluster']}",
        f"- mixed-role NL groups: {role_structure['mixed_groups']} / {role_structure['total_groups']} ({role_structure['mixed_group_fraction']:.1%})",
        f"- mixed groups with exactly one higher-signal candidate: {role_structure['mixed_groups_with_one_higher_candidate']}",
        f"- higher-signal candidates per mixed group: {role_structure['higher_candidate_count_distribution_mixed']}",
        "",
        "Cluster profiles:",
        "",
    ]
    for profile in profiles:
        lines.append(
            f"- cluster {profile['cluster']}: n={profile['n']}; projects={profile['projects']}; topologies={profile['topologies']}; kinds={profile['declaration_kinds']}; medoid={profile['medoid_instance_id']}"
        )
        lines.append(f"  strongest signals: {profile['strongest_standardized_features'][:5]}")
    lines.extend(
        [
            "",
            "## Legacy-constraint metric benchmark",
            "",
            f"Best mean held-out result: `{best_metric['method']}` on `{best_metric['representation']}` = {best_metric['mean_accuracy']:.1%} +/- {best_metric['std_accuracy']:.1%} across {int(best_metric['successful_splits'])} splits.",
            "",
            markdown_table(metric_aggregate),
            "",
            "Because the legacy question was generic similarity, this experiment diagnoses metric estimators; it does not validate resolution-case semantics.",
            "",
            "## Immediate next action",
            "",
            "Label the active queue with `same`, `different`, or `uncertain` according to resolution behavior. Refit ITML and the regularized diagonal metric at 10/25/50/100 constraints, then test whether behavioral supervision improves held-out project retrieval and cluster routing.",
            "",
            "## Representative medoids",
            "",
        ]
    )
    for item in exemplars:
        lines.extend(
            [
                f"### Cluster {item['cluster']}",
                "",
                f"- {item['database']} / {item['topology']}",
                f"- NL: {item['nl']}",
                f"- FL: `{item['fl']}`",
                "",
            ]
        )
    (HERE / "experiment_report.md").write_text("\n".join(lines), encoding="utf-8")


def markdown_table(frame: pd.DataFrame) -> str:
    """Render a small DataFrame without pandas' optional tabulate dependency."""
    headers = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        values = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append(f"{float(value):.3f}" if np.isfinite(value) else "NA")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    df, blocks = load_feature_table()
    metadata_columns = [
        "instance_id",
        "source_database",
        "group_id",
        "nl_id",
        "fl_id",
        "fl_name",
        "fl_kind",
        "category",
        "fl_group_size",
        "nl_text",
        "fl_statement",
    ]
    all_feature_columns = sorted({column for columns in blocks.values() for column in columns})
    df[metadata_columns + all_feature_columns].to_csv(HERE / "pair_feature_table.csv", index=False)
    (HERE / "feature_manifest.json").write_text(
        json.dumps({"blocks": blocks, "representations": representation_columns(blocks)}, indent=2), encoding="utf-8"
    )

    clustering, matrices = run_clustering(df, blocks)
    clustering.to_csv(HERE / "clustering_results.csv", index=False)
    eligible = clustering[(clustering["representation"] != "hybrid_with_context") & (clustering["k"] <= 6)]
    selected = eligible.sort_values("selection_score", ascending=False).iloc[0]
    selected_rep = str(selected["representation"])
    selected_k = int(selected["k"])
    x = matrices[selected_rep]
    hard = df[df["fl_group_size"] > 1].reset_index(drop=True)
    labels, coassoc = consensus_labels(x, selected_k)
    np.save(HERE / "consensus_coassociation.npy", coassoc)
    assignments = hard[
        ["instance_id", "source_database", "group_id", "nl_id", "fl_id", "category", "fl_group_size"]
    ].copy()
    assignments["cluster"] = labels
    assignments.to_csv(HERE / "cluster_assignments.csv", index=False)
    profiles, exemplars = cluster_profiles(
        hard,
        x,
        labels,
        representation_columns(blocks)[selected_rep],
    )
    relative_signal_means = {
        int(cluster): float(hard.loc[labels == cluster, "rel_rank__c_NL_to_FL"].mean())
        for cluster in np.unique(labels)
    }
    higher_cluster = max(relative_signal_means, key=relative_signal_means.get)
    assignments["role_label"] = np.where(
        labels == higher_cluster, "higher_relative_signal", "lower_relative_signal"
    )
    role_by_group = assignments.groupby("group_id")["role_label"].agg(list)
    mixed = role_by_group[role_by_group.map(lambda values: len(set(values)) > 1)]
    higher_counts = mixed.map(lambda values: values.count("higher_relative_signal"))
    role_structure = {
        "higher_relative_signal_cluster": int(higher_cluster),
        "relative_signal_means_by_cluster": {
            str(cluster): value for cluster, value in relative_signal_means.items()
        },
        "total_groups": int(len(role_by_group)),
        "mixed_groups": int(len(mixed)),
        "mixed_group_fraction": float(len(mixed) / len(role_by_group)),
        "mixed_groups_with_one_higher_candidate": int((higher_counts == 1).sum()),
        "higher_candidate_count_distribution_mixed": {
            str(int(k)): int(v) for k, v in higher_counts.value_counts().sort_index().items()
        },
        "mixed_fraction_by_topology": {
            topology: float(
                assignments[assignments["category"] == topology]
                .groupby("group_id")["role_label"]
                .nunique()
                .gt(1)
                .mean()
            )
            for topology in sorted(assignments["category"].unique())
        },
    }
    (HERE / "role_structure.json").write_text(json.dumps(role_structure, indent=2), encoding="utf-8")
    assignments.to_csv(HERE / "cluster_assignments.csv", index=False)
    (HERE / "cluster_profiles.json").write_text(
        json.dumps({"selected": selected.to_dict(), "profiles": profiles, "exemplars": exemplars}, indent=2),
        encoding="utf-8",
    )

    metric_raw, metric_aggregate, component_info = run_metric_learning(df, blocks)
    metric_raw.to_csv(HERE / "metric_learning_split_results.csv", index=False)
    metric_aggregate.to_csv(HERE / "metric_learning_aggregate.csv", index=False)
    (HERE / "legacy_constraint_diagnostics.json").write_text(json.dumps(component_info, indent=2), encoding="utf-8")

    queue = active_queue(hard, x, coassoc)
    queue.to_csv(HERE / "active_constraint_queue.csv", index=False)
    write_queue_markdown(queue)
    save_plots(hard, x, labels, clustering, metric_aggregate)
    write_report(
        df,
        hard,
        blocks,
        clustering,
        selected,
        profiles,
        exemplars,
        metric_aggregate,
        component_info,
        queue,
        role_structure,
    )
    print(
        json.dumps(
            {
                "selected_clustering": selected.to_dict(),
                "metric_results": metric_aggregate.to_dict(orient="records"),
                "outputs": sorted(path.name for path in HERE.iterdir() if path.is_file()),
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
