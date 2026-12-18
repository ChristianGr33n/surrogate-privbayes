"""Phase 3 unit tests for bounded-DP PrivBayes structure selection, accounting, and sampling."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.config import (
    DEFAULT_SEED,
    SUPPORTED_DATASETS,
    get_schema_path,
    get_split_paths,
    get_surrogate_paths,
)
from src.privbayes import (
    DEFAULT_MAX_CPT_CELLS,
    DEFAULT_MAX_DEGREE,
    DEFAULT_MAX_PARENT_DOMAIN,
    compute_mi_score,
    compute_r_score,
    compute_r_sensitivity,
    fit_and_sample_privbayes,
)


def _load_dataset_bundle(dataset: str) -> dict[str, Any]:
    """Load schema, private training split, public split, and LLM surrogate for tests."""
    schema = json.loads(get_schema_path(dataset).read_text(encoding="utf-8"))
    split_paths = get_split_paths(dataset)
    surrogate_paths = get_surrogate_paths(dataset)

    if dataset == "adult":
        private_df = pd.read_csv(split_paths["private_train_small"], keep_default_na=False)
        public_method = "public_oracle"
        public_df = pd.read_csv(split_paths["public_oracle"], keep_default_na=False)
    else:
        private_df = pd.read_csv(split_paths["private_train"], keep_default_na=False)
        public_method = "public_traditional"
        public_df = pd.read_csv(split_paths["public_traditional"], keep_default_na=False)

    llm_df = pd.read_csv(surrogate_paths["llm"], keep_default_na=False)
    return {
        "schema": schema,
        "private_df": private_df,
        "public_method": public_method,
        "public_df": public_df,
        "llm_df": llm_df,
    }


def _mean_1way_tvd(real_df: pd.DataFrame, synth_df: pd.DataFrame, schema: dict[str, Any]) -> float:
    """Compute average Total Variation Distance across all 1-way marginals."""
    tvds: list[float] = []
    for col_spec in schema["columns"]:
        col = col_spec["name"]
        vals = col_spec["values"]
        p_real = real_df[col].value_counts(normalize=True).reindex(vals, fill_value=0.0).to_numpy()
        p_synth = synth_df[col].value_counts(normalize=True).reindex(vals, fill_value=0.0).to_numpy()
        tvds.append(float(0.5 * np.abs(p_real - p_synth).sum()))
    return float(np.mean(tvds))


def _mean_2way_tvd(real_df: pd.DataFrame, synth_df: pd.DataFrame, schema: dict[str, Any]) -> float:
    """Compute average Total Variation Distance across all (d choose 2) 2-way marginals."""
    col_values = {col["name"]: col["values"] for col in schema["columns"]}
    col_names = list(col_values.keys())
    tvds: list[float] = []

    for col_a, col_b in itertools.combinations(col_names, 2):
        idx = pd.MultiIndex.from_product([col_values[col_a], col_values[col_b]])
        p_real = (
            real_df.groupby([col_a, col_b])
            .size()
            .div(len(real_df))
            .reindex(idx, fill_value=0.0)
            .to_numpy()
        )
        p_synth = (
            synth_df.groupby([col_a, col_b])
            .size()
            .div(len(synth_df))
            .reindex(idx, fill_value=0.0)
            .to_numpy()
        )
        tvds.append(float(0.5 * np.abs(p_real - p_synth).sum()))
    return float(np.mean(tvds))


def test_r_sensitivity_and_score_properties() -> None:
    """Bounded-DP R sensitivity and dependence scores behave accurately."""
    assert compute_r_sensitivity(1000, is_binary=False) == pytest.approx(3.0 / 1000.0)
    assert compute_r_sensitivity(1000, is_binary=True) == pytest.approx(2.0 / 1000.0)

    # Independent uniform product grid: R == 0 and MI == 0
    x_ind = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    pi_ind = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
    assert compute_r_score(x_ind, pi_ind, x_dom=3, pi_dom=2) == pytest.approx(0.0)
    assert compute_mi_score(x_ind, pi_ind, x_dom=3, pi_dom=2) == pytest.approx(0.0)

    # Perfectly correlated binary variables: R == 0.5 and MI == ln(2)
    x_corr = np.array([0, 0, 1, 1], dtype=np.int64)
    pi_corr = np.array([0, 0, 1, 1], dtype=np.int64)
    assert compute_r_score(x_corr, pi_corr, x_dom=2, pi_dom=2) == pytest.approx(0.5)
    assert compute_mi_score(x_corr, pi_corr, x_dom=2, pi_dom=2) == pytest.approx(np.log(2.0))


@pytest.mark.parametrize("dataset", SUPPORTED_DATASETS)
def test_exact_privacy_budget_accounting(dataset: str) -> None:
    """Verify eps_select + eps_measure == eps_total across all methods and splits."""
    bundle = _load_dataset_bundle(dataset)
    schema = bundle["schema"]
    private_df = bundle["private_df"]

    for eps in (0.2, 1.0, 4.0):
        for select_frac in (0.5, 0.2):
            res = fit_and_sample_privbayes(
                private_df=private_df,
                schema=schema,
                eps_total=eps,
                method="standard_privbayes",
                seed=DEFAULT_SEED,
                select_frac=select_frac,
                n_synth=50,
            )
            assert abs((res.eps_select + res.eps_measure) - eps) < 1e-12
            assert res.eps_select == pytest.approx(select_frac * eps)
            assert res.eps_measure == pytest.approx((1.0 - select_frac) * eps)
            assert res.eps_select > 0.0

        zero_cost_configs = [
            ("surrogate_llm", bundle["llm_df"]),
            ("surrogate_random", None),
            (bundle["public_method"], bundle["public_df"]),
            ("oracle_private", None),
        ]
        for method_name, proxy in zero_cost_configs:
            res = fit_and_sample_privbayes(
                private_df=private_df,
                schema=schema,
                eps_total=eps,
                method=method_name,
                seed=DEFAULT_SEED,
                proxy_df=proxy,
                select_frac=0.5,  # Must be ignored for zero-cost methods
                n_synth=50,
            )
            assert res.eps_select == 0.0
            assert res.eps_measure == pytest.approx(eps)
            assert abs((res.eps_select + res.eps_measure) - eps) < 1e-12


@pytest.mark.parametrize("dataset", SUPPORTED_DATASETS)
def test_dag_and_cpt_validity(dataset: str) -> None:
    """Learned Bayesian Networks are valid DAGs and noisy CPTs are valid distributions."""
    bundle = _load_dataset_bundle(dataset)
    schema = bundle["schema"]
    col_names = [col["name"] for col in schema["columns"]]
    dom_by_col = {col["name"]: len(col["values"]) for col in schema["columns"]}

    configs = [
        ("standard_privbayes", None),
        ("surrogate_llm", bundle["llm_df"]),
        ("surrogate_random", None),
        (bundle["public_method"], bundle["public_df"]),
        ("oracle_private", None),
    ]
    for method_name, proxy in configs:
        res = fit_and_sample_privbayes(
            private_df=bundle["private_df"],
            schema=schema,
            eps_total=1.0,
            method=method_name,
            seed=DEFAULT_SEED,
            proxy_df=proxy,
            n_synth=100,
        )
        assert res.network.is_valid_dag(col_names, max_degree=DEFAULT_MAX_DEGREE)
        assert set(res.cpts.keys()) == set(col_names)

        for col_name, cpt in res.cpts.items():
            assert not np.isnan(cpt).any()
            assert np.all(cpt >= 0.0)
            assert np.allclose(cpt.sum(axis=1), 1.0, atol=1e-12)

            parents = res.network.parents[col_name]
            if parents:
                pi_dom = int(np.prod([dom_by_col[p] for p in parents]))
                assert pi_dom <= DEFAULT_MAX_PARENT_DOMAIN
                assert pi_dom * dom_by_col[col_name] <= DEFAULT_MAX_CPT_CELLS


@pytest.mark.parametrize("dataset", SUPPORTED_DATASETS)
def test_surrogate_llm_zero_leakage_invariance(dataset: str) -> None:
    """surrogate_llm selects the exact same DAG regardless of private_train contents."""
    bundle = _load_dataset_bundle(dataset)
    schema = bundle["schema"]
    real_private = bundle["private_df"]

    # Construct a completely different constant/adversarial private dataset
    constant_row = {col["name"]: col["values"][-1] for col in schema["columns"]}
    fake_private = pd.DataFrame([constant_row] * 300)

    res_real = fit_and_sample_privbayes(
        private_df=real_private,
        schema=schema,
        eps_total=1.0,
        method="surrogate_llm",
        seed=DEFAULT_SEED,
        proxy_df=bundle["llm_df"],
        n_synth=50,
    )
    res_fake = fit_and_sample_privbayes(
        private_df=fake_private,
        schema=schema,
        eps_total=1.0,
        method="surrogate_llm",
        seed=DEFAULT_SEED,
        proxy_df=bundle["llm_df"],
        n_synth=50,
    )

    assert res_real.network.order == res_fake.network.order
    assert res_real.network.parents == res_fake.network.parents
    assert res_real.network.edges == res_fake.network.edges


@pytest.mark.parametrize("dataset", SUPPORTED_DATASETS)
def test_convergence_and_noise_monotonicity(dataset: str) -> None:
    """High budget converges closely to private marginals; tight budget has higher error."""
    bundle = _load_dataset_bundle(dataset)
    schema = bundle["schema"]
    private_df = bundle["private_df"]

    for method_name in ("standard_privbayes", "oracle_private"):
        res_high = fit_and_sample_privbayes(
            private_df=private_df,
            schema=schema,
            eps_total=1000.0,
            method=method_name,
            seed=DEFAULT_SEED,
            n_synth=5000,
        )
        res_low = fit_and_sample_privbayes(
            private_df=private_df,
            schema=schema,
            eps_total=0.1,
            method=method_name,
            seed=DEFAULT_SEED,
            n_synth=5000,
        )

        tvd_1way_high = _mean_1way_tvd(private_df, res_high.synthetic_df, schema)
        tvd_2way_high = _mean_2way_tvd(private_df, res_high.synthetic_df, schema)
        tvd_2way_low = _mean_2way_tvd(private_df, res_low.synthetic_df, schema)

        assert tvd_1way_high < 0.025, f"{dataset}/{method_name} high-eps 1-way TVD={tvd_1way_high}"
        assert tvd_2way_high < 0.05, f"{dataset}/{method_name} high-eps 2-way TVD={tvd_2way_high}"
        assert tvd_2way_low > tvd_2way_high + 0.05, (
            f"{dataset}/{method_name} low-eps TVD ({tvd_2way_low:.4f}) "
            f"not substantially higher than high-eps ({tvd_2way_high:.4f})"
        )


@pytest.mark.parametrize("dataset", SUPPORTED_DATASETS)
def test_reproducibility_rng_isolation_and_schema_conformance(
    dataset: str,
    tmp_path: Path,
) -> None:
    """Same seed reproduces identical synthetic CSVs without mutating global RNG state."""
    bundle = _load_dataset_bundle(dataset)
    schema = bundle["schema"]
    expected_cols = [col["name"] for col in schema["columns"]]

    np.random.seed(2026)
    state_before = np.random.get_state()

    res_a = fit_and_sample_privbayes(
        private_df=bundle["private_df"],
        schema=schema,
        eps_total=1.0,
        method="surrogate_llm",
        seed=DEFAULT_SEED,
        proxy_df=bundle["llm_df"],
        n_synth=200,
    )
    res_b = fit_and_sample_privbayes(
        private_df=bundle["private_df"],
        schema=schema,
        eps_total=1.0,
        method="surrogate_llm",
        seed=DEFAULT_SEED,
        proxy_df=bundle["llm_df"],
        n_synth=200,
    )

    state_after = np.random.get_state()
    assert state_before[0] == state_after[0]
    assert np.array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]

    pd.testing.assert_frame_equal(res_a.synthetic_df, res_b.synthetic_df)
    assert res_a.network == res_b.network

    csv_path = tmp_path / f"{dataset}_synth.csv"
    res_a.synthetic_df.to_csv(csv_path, index=False)
    loaded_default = pd.read_csv(csv_path)
    assert list(loaded_default.columns) == expected_cols
    assert not loaded_default.isna().any().any()
    assert len(loaded_default) == 200

    for col_spec in schema["columns"]:
        col_name = col_spec["name"]
        assert set(loaded_default[col_name].astype(str).unique()).issubset(
            set(col_spec["values"])
        )
