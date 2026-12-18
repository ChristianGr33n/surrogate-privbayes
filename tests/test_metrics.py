"""Phase 4 unit tests for marginal TVD, schema-fixed ML utility, and DAG structure metrics."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from src.config import (
    DEFAULT_SEED,
    SUPPORTED_DATASETS,
    get_schema_path,
    get_split_paths,
)
from src.metrics import (
    build_schema_onehot_encoder,
    compute_all_2way_tvd,
    compute_dag_undirected_jaccard,
    evaluate_dag_structure,
    evaluate_downstream_utility,
    evaluate_marginal_fidelity,
)
from src.privbayes import select_structure_external, select_structure_random


def _load_schema_and_splits(dataset: str) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Load public schema, private_train, and private_test for ``dataset``."""
    schema = json.loads(get_schema_path(dataset).read_text(encoding="utf-8"))
    split_paths = get_split_paths(dataset)
    train_key = "private_train_small" if dataset == "adult" else "private_train"
    train_df = pd.read_csv(split_paths[train_key], keep_default_na=False)
    test_df = pd.read_csv(split_paths["private_test"], keep_default_na=False)
    return schema, train_df, test_df


@pytest.mark.parametrize("dataset", SUPPORTED_DATASETS)
def test_tvd_identity_and_disjoint_bounds(dataset: str) -> None:
    """TVD equals 0.0 for identical datasets, 1.0 for disjoint ones, and covers all pairs."""
    schema, train_df, _ = _load_schema_and_splits(dataset)
    expected_pairs = 78 if dataset == "adult" else 55

    identical = evaluate_marginal_fidelity(train_df, train_df, schema)
    assert identical["num_2way_pairs"] == expected_pairs
    assert identical["mean_1way_tvd"] == pytest.approx(0.0)
    assert identical["max_1way_tvd"] == pytest.approx(0.0)
    assert identical["mean_2way_tvd"] == pytest.approx(0.0)
    assert identical["max_2way_tvd"] == pytest.approx(0.0)

    first_row = {col["name"]: col["values"][0] for col in schema["columns"]}
    last_row = {col["name"]: col["values"][-1] for col in schema["columns"]}
    df_first = pd.DataFrame([first_row] * 25)
    df_last = pd.DataFrame([last_row] * 25)

    pair_tvds = compute_all_2way_tvd(df_first, df_last, schema)
    assert len(pair_tvds) == expected_pairs

    disjoint = evaluate_marginal_fidelity(df_first, df_last, schema)
    assert disjoint["mean_1way_tvd"] == pytest.approx(1.0)
    assert disjoint["mean_2way_tvd"] == pytest.approx(1.0)
    assert disjoint["max_2way_tvd"] == pytest.approx(1.0)


@pytest.mark.parametrize("dataset", SUPPORTED_DATASETS)
def test_schema_fixed_onehot_handles_missing_and_unseen_categories(dataset: str) -> None:
    """Schema-fixed OneHotEncoder handles subset-only train data and unseen test categories."""
    schema, _, test_df = _load_schema_and_splits(dataset)
    encoder, feature_cols, _, _ = build_schema_onehot_encoder(schema)
    expected_dim = sum(len(col["values"]) for col in schema["columns"] if col["name"] != schema["target_column"])
    assert encoder.transform(test_df[feature_cols].iloc[:5]).shape == (5, expected_dim)

    row_a = {col["name"]: col["values"][0] for col in schema["columns"]}
    row_b = {col["name"]: col["values"][-1] for col in schema["columns"]}
    sparse_train = pd.DataFrame([row_a] * 30 + [row_b] * 30)

    perturbed_test = test_df.copy()
    perturbed_test.loc[perturbed_test.index[0], feature_cols[0]] = "__UNSEEN_CATEGORY__"

    metrics = evaluate_downstream_utility(sparse_train, perturbed_test, schema, seed=DEFAULT_SEED)
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert 0.0 <= metrics["hgb_roc_auc"] <= 1.0
    assert 0.0 <= metrics["hgb_macro_f1"] <= 1.0


@pytest.mark.parametrize("dataset", SUPPORTED_DATASETS)
def test_single_class_synthetic_target_returns_half_auc(dataset: str) -> None:
    """Single-class synthetic target returns roc_auc=0.5 cleanly without crashing."""
    schema, _, test_df = _load_schema_and_splits(dataset)
    row_a = {col["name"]: col["values"][0] for col in schema["columns"]}
    row_b = {col["name"]: col["values"][-1] for col in schema["columns"]}
    target_col = schema["target_column"]
    row_b[target_col] = row_a[target_col]

    degenerate_train = pd.DataFrame([row_a] * 25 + [row_b] * 25)
    metrics = evaluate_downstream_utility(degenerate_train, test_df, schema, seed=DEFAULT_SEED)
    assert metrics["roc_auc"] == pytest.approx(0.5)
    assert metrics["hgb_roc_auc"] == pytest.approx(0.5)
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert 0.0 <= metrics["hgb_macro_f1"] <= 1.0


@pytest.mark.parametrize("dataset", SUPPORTED_DATASETS)
def test_dag_structure_metrics(dataset: str) -> None:
    """DAG structural diagnostics report valid MI sums, cell counts, and Jaccard overlap."""
    schema, train_df, _ = _load_schema_and_splits(dataset)
    oracle_net = select_structure_external(train_df, schema)
    random_net = select_structure_random(schema, seed=DEFAULT_SEED)

    assert compute_dag_undirected_jaccard(oracle_net, oracle_net) == pytest.approx(1.0)
    self_eval = evaluate_dag_structure(
        oracle_net, train_df, schema, reference_network=oracle_net
    )
    rand_eval = evaluate_dag_structure(
        random_net, train_df, schema, reference_network=oracle_net
    )

    assert self_eval["dag_edge_count"] == len(oracle_net.edges)
    assert self_eval["dag_true_mi_sum"] >= rand_eval["dag_true_mi_sum"]
    assert self_eval["dag_mean_cpt_cells"] >= 1.0
    assert self_eval["dag_undirected_jaccard"] == pytest.approx(1.0)
    assert 0.0 <= rand_eval["dag_undirected_jaccard"] <= 1.0


@pytest.mark.parametrize("dataset", SUPPORTED_DATASETS)
def test_real_data_ceiling_above_random(dataset: str) -> None:
    """Real private_train -> private_test ceiling achieves meaningful ROC-AUC."""
    schema, train_df, test_df = _load_schema_and_splits(dataset)
    ceiling = evaluate_downstream_utility(train_df, test_df, schema, seed=DEFAULT_SEED)
    assert ceiling["roc_auc"] > 0.60
    assert ceiling["hgb_roc_auc"] > 0.60
