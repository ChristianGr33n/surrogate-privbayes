"""Evaluation metrics for DP synthetic tabular data and Bayesian Network structure.

Covers:
  - Marginal fidelity: 1-way TVD and all-pairs 2-way TVD across all (d choose 2) pairs.
  - Downstream ML utility: schema-fixed one-hot Logistic Regression and
    HistGradientBoosting evaluation on held-out private_test.
  - Structural diagnostics: true pairwise MI sum along learned DAG edges, edge
    count, mean CPT cell count, and undirected Jaccard edge overlap.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

from src.config import DEFAULT_SEED
from src.privbayes import BayesianNetwork, compute_mi_score, encode_dataframe

POSITIVE_CLASS_BY_TARGET: dict[str, str] = {
    "income": ">50K",
    "MOVI_21_1": "Yes",
}


def compute_1way_tvd(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    schema: dict[str, Any],
) -> dict[str, float]:
    """Compute Total Variation Distance for every 1-way marginal."""
    real_enc, col_names, domain_sizes = encode_dataframe(real_df, schema)
    synth_enc, _, _ = encode_dataframe(synth_df, schema)

    n_real = float(len(real_df))
    n_synth = float(len(synth_df))
    if n_real == 0.0 or n_synth == 0.0:
        raise ValueError("Both real_df and synth_df must be non-empty.")

    tvds: dict[str, float] = {}
    for col_idx, col_name in enumerate(col_names):
        dom = domain_sizes[col_idx]
        p_real = np.bincount(real_enc[:, col_idx], minlength=dom).astype(np.float64) / n_real
        p_synth = np.bincount(synth_enc[:, col_idx], minlength=dom).astype(np.float64) / n_synth
        tvds[col_name] = float(0.5 * np.abs(p_real - p_synth).sum())
    return tvds


def compute_all_2way_tvd(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    schema: dict[str, Any],
) -> dict[tuple[str, str], float]:
    """Compute Total Variation Distance across all (d choose 2) 2-way marginals."""
    real_enc, col_names, domain_sizes = encode_dataframe(real_df, schema)
    synth_enc, _, _ = encode_dataframe(synth_df, schema)

    n_real = float(len(real_df))
    n_synth = float(len(synth_df))
    if n_real == 0.0 or n_synth == 0.0:
        raise ValueError("Both real_df and synth_df must be non-empty.")

    tvds: dict[tuple[str, str], float] = {}
    for idx_a, idx_b in itertools.combinations(range(len(col_names)), 2):
        dom_a = domain_sizes[idx_a]
        dom_b = domain_sizes[idx_b]
        joint_dom = dom_a * dom_b

        real_joint = real_enc[:, idx_a] * dom_b + real_enc[:, idx_b]
        synth_joint = synth_enc[:, idx_a] * dom_b + synth_enc[:, idx_b]

        p_real = np.bincount(real_joint, minlength=joint_dom).astype(np.float64) / n_real
        p_synth = np.bincount(synth_joint, minlength=joint_dom).astype(np.float64) / n_synth

        tvds[(col_names[idx_a], col_names[idx_b])] = float(0.5 * np.abs(p_real - p_synth).sum())
    return tvds


def evaluate_marginal_fidelity(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    schema: dict[str, Any],
) -> dict[str, float | int]:
    """Return summary 1-way and all-pairs 2-way TVD metrics."""
    tvd_1way = list(compute_1way_tvd(real_df, synth_df, schema).values())
    tvd_2way = list(compute_all_2way_tvd(real_df, synth_df, schema).values())
    return {
        "mean_1way_tvd": float(np.mean(tvd_1way)),
        "max_1way_tvd": float(np.max(tvd_1way)),
        "mean_2way_tvd": float(np.mean(tvd_2way)),
        "max_2way_tvd": float(np.max(tvd_2way)),
        "num_2way_pairs": len(tvd_2way),
    }


def build_schema_onehot_encoder(
    schema: dict[str, Any],
) -> tuple[OneHotEncoder, list[str], str, str]:
    """Fit a schema-fixed OneHotEncoder strictly from public domain categories."""
    target_col = str(schema["target_column"])
    feature_specs = [col for col in schema["columns"] if col["name"] != target_col]
    feature_cols = [col["name"] for col in feature_specs]
    categories = [list(col["values"]) for col in feature_specs]

    target_spec = next(col for col in schema["columns"] if col["name"] == target_col)
    target_values = list(target_spec["values"])
    positive_label = POSITIVE_CLASS_BY_TARGET.get(target_col, target_values[1])

    encoder = OneHotEncoder(
        categories=categories,
        sparse_output=False,
        handle_unknown="ignore",
        dtype=np.float64,
    )
    dummy_row = pd.DataFrame([{col["name"]: col["values"][0] for col in feature_specs}])
    encoder.fit(dummy_row[feature_cols])
    return encoder, feature_cols, target_col, positive_label


def prepare_encoded_test_set(
    test_df: pd.DataFrame,
    schema: dict[str, Any],
) -> tuple[OneHotEncoder, list[str], str, str, np.ndarray, np.ndarray]:
    """Pre-encode a held-out test split using a schema-fixed OneHotEncoder."""
    encoder, feature_cols, target_col, positive_label = build_schema_onehot_encoder(schema)
    x_test = encoder.transform(test_df[feature_cols].astype(str))
    y_test = (test_df[target_col].astype(str) == positive_label).to_numpy(dtype=np.int64)
    return encoder, feature_cols, target_col, positive_label, x_test, y_test


def evaluate_downstream_utility(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    schema: dict[str, Any],
    seed: int = DEFAULT_SEED,
    precomputed_test: tuple[
        OneHotEncoder, list[str], str, str, np.ndarray, np.ndarray
    ] | None = None,
) -> dict[str, float]:
    """Train classifiers on ``train_df`` and evaluate ROC-AUC & Macro-F1 on ``test_df``."""
    if precomputed_test is None:
        encoder, feature_cols, target_col, positive_label, x_test, y_test = (
            prepare_encoded_test_set(test_df, schema)
        )
    else:
        encoder, feature_cols, target_col, positive_label, x_test, y_test = precomputed_test

    x_train = encoder.transform(train_df[feature_cols].astype(str))
    y_train = (train_df[target_col].astype(str) == positive_label).to_numpy(dtype=np.int64)

    unique_train = np.unique(y_train)
    unique_test = np.unique(y_test)
    if len(unique_train) < 2 or len(unique_test) < 2:
        majority_pred = np.full(len(y_test), int(unique_train[0]), dtype=np.int64)
        fallback_f1 = float(
            f1_score(y_test, majority_pred, average="macro", zero_division=0)
        )
        return {
            "roc_auc": 0.5,
            "macro_f1": fallback_f1,
            "hgb_roc_auc": 0.5,
            "hgb_macro_f1": fallback_f1,
        }

    lr = LogisticRegression(max_iter=500, random_state=seed, solver="lbfgs")
    lr.fit(x_train, y_train)
    lr_probs = lr.predict_proba(x_test)[:, 1]
    lr_preds = lr.predict(x_test)

    hgb = HistGradientBoostingClassifier(
        max_iter=100,
        max_depth=6,
        random_state=seed,
    )
    hgb.fit(x_train, y_train)
    hgb_probs = hgb.predict_proba(x_test)[:, 1]
    hgb_preds = hgb.predict(x_test)

    return {
        "roc_auc": float(roc_auc_score(y_test, lr_probs)),
        "macro_f1": float(f1_score(y_test, lr_preds, average="macro", zero_division=0)),
        "hgb_roc_auc": float(roc_auc_score(y_test, hgb_probs)),
        "hgb_macro_f1": float(f1_score(y_test, hgb_preds, average="macro", zero_division=0)),
    }


def compute_pairwise_true_mi_matrix(
    private_df: pd.DataFrame,
    schema: dict[str, Any],
) -> dict[tuple[str, str], float]:
    """Compute exact pairwise Mutual Information on ``private_df`` for all column pairs."""
    encoded, col_names, domain_sizes = encode_dataframe(private_df, schema)
    mi_map: dict[tuple[str, str], float] = {}
    for idx_a, idx_b in itertools.combinations(range(len(col_names)), 2):
        score = compute_mi_score(
            encoded[:, idx_a],
            encoded[:, idx_b],
            domain_sizes[idx_a],
            domain_sizes[idx_b],
        )
        key = (
            min(col_names[idx_a], col_names[idx_b]),
            max(col_names[idx_a], col_names[idx_b]),
        )
        mi_map[key] = score
    return mi_map


def compute_dag_undirected_jaccard(
    net_a: BayesianNetwork,
    net_b: BayesianNetwork,
) -> float:
    """Compute Jaccard similarity between undirected edge sets of two DAGs."""
    edges_a = {frozenset((u, v)) for u, v in net_a.edges}
    edges_b = {frozenset((u, v)) for u, v in net_b.edges}
    union = edges_a | edges_b
    if not union:
        return 1.0
    return float(len(edges_a & edges_b) / len(union))


def evaluate_dag_structure(
    network: BayesianNetwork,
    private_df: pd.DataFrame,
    schema: dict[str, Any],
    pairwise_mi: dict[tuple[str, str], float] | None = None,
    reference_network: BayesianNetwork | None = None,
) -> dict[str, float | int]:
    """Evaluate structural signal captured by ``network`` against ``private_df``."""
    mi_map = (
        pairwise_mi
        if pairwise_mi is not None
        else compute_pairwise_true_mi_matrix(private_df, schema)
    )
    dom_by_col = {col["name"]: len(col["values"]) for col in schema["columns"]}

    true_mi_sum = 0.0
    for u, v in network.edges:
        key = (min(u, v), max(u, v))
        true_mi_sum += mi_map[key]

    cpt_cells_per_node = [
        dom_by_col[col] * math.prod(dom_by_col[p] for p in parents)
        for col, parents in network.parents.items()
    ]
    jaccard = (
        compute_dag_undirected_jaccard(network, reference_network)
        if reference_network is not None
        else float("nan")
    )

    return {
        "dag_true_mi_sum": float(true_mi_sum),
        "dag_edge_count": len(network.edges),
        "dag_mean_cpt_cells": float(np.mean(cpt_cells_per_node)),
        "dag_undirected_jaccard": jaccard,
    }
