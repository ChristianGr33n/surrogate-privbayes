"""CLI experiment runner for Phase 4 multi-regime PrivBayes evaluation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    DEFAULT_SEED,
    RESULTS_DIR,
    get_schema_path,
    get_split_paths,
    get_surrogate_paths,
)
from src.metrics import (
    compute_pairwise_true_mi_matrix,
    evaluate_dag_structure,
    evaluate_downstream_utility,
    evaluate_marginal_fidelity,
    prepare_encoded_test_set,
)
from src.privbayes import (
    fit_and_sample_privbayes,
    select_structure_external,
)

FULL_EPSILONS: list[float] = [0.2, 0.5, 1.0, 2.0, 4.0, 8.0]
FULL_SEEDS: list[int] = [0, 1, 2, 3, 4]
QUICK_EPSILONS: list[float] = [0.5, 2.0]
QUICK_SEEDS: list[int] = [0, 1]

REGIMES: tuple[str, ...] = ("adult_small", "adult_large", "edad")

METHOD_SPECS: list[tuple[str, str, float]] = [
    ("standard_privbayes_50", "standard_privbayes", 0.5),
    ("standard_privbayes_20", "standard_privbayes", 0.2),
    ("surrogate_llm", "surrogate_llm", 0.0),
    ("surrogate_random", "surrogate_random", 0.0),
    ("public_proxy", "public_proxy", 0.0),
    ("oracle_private", "oracle_private", 0.0),
]

AGGREGATED_METRIC_COLS: tuple[str, ...] = (
    "mean_1way_tvd",
    "max_1way_tvd",
    "mean_2way_tvd",
    "max_2way_tvd",
    "roc_auc",
    "macro_f1",
    "hgb_roc_auc",
    "hgb_macro_f1",
    "dag_true_mi_sum",
    "dag_edge_count",
    "dag_mean_cpt_cells",
    "dag_undirected_jaccard",
    "elapsed_sec",
)


def _load_regime_bundle(regime: str) -> dict[str, Any]:
    """Load schema, train/test splits, proxies, and precomputed diagnostics for a regime."""
    if regime in ("adult_small", "adult_large"):
        dataset = "adult"
        split_paths = get_split_paths("adult")
        surrogate_paths = get_surrogate_paths("adult")
        train_key = "private_train_small" if regime == "adult_small" else "private_train"
        public_method = "public_oracle"
        public_df = pd.read_csv(split_paths["public_oracle"], keep_default_na=False)
    elif regime == "edad":
        dataset = "edad"
        split_paths = get_split_paths("edad")
        surrogate_paths = get_surrogate_paths("edad")
        train_key = "private_train"
        public_method = "public_traditional"
        public_df = pd.read_csv(split_paths["public_traditional"], keep_default_na=False)
    else:
        raise ValueError(f"Unsupported regime '{regime}'. Expected one of {REGIMES}.")

    schema = json.loads(get_schema_path(dataset).read_text(encoding="utf-8"))
    private_train_df = pd.read_csv(split_paths[train_key], keep_default_na=False)
    private_test_df = pd.read_csv(split_paths["private_test"], keep_default_na=False)
    llm_df = pd.read_csv(surrogate_paths["llm"], keep_default_na=False)

    precomputed_test = prepare_encoded_test_set(private_test_df, schema)
    real_ceiling = evaluate_downstream_utility(
        train_df=private_train_df,
        test_df=private_test_df,
        schema=schema,
        seed=DEFAULT_SEED,
        precomputed_test=precomputed_test,
    )
    pairwise_true_mi = compute_pairwise_true_mi_matrix(private_train_df, schema)
    oracle_network = select_structure_external(private_train_df, schema)

    return {
        "regime": regime,
        "dataset": dataset,
        "schema": schema,
        "private_train": private_train_df,
        "private_test": private_test_df,
        "public_proxy_df": public_df,
        "public_proxy_method": public_method,
        "surrogate_llm_df": llm_df,
        "precomputed_test": precomputed_test,
        "real_ceiling": real_ceiling,
        "pairwise_true_mi": pairwise_true_mi,
        "oracle_network": oracle_network,
    }


def _summarize_results(results_df: pd.DataFrame) -> pd.DataFrame:
    """Compute ordered mean and std summary rows grouped by (regime, method, eps_total)."""
    regime_order = {r: idx for idx, r in enumerate(REGIMES)}
    method_order = {m[0]: idx for idx, m in enumerate(METHOD_SPECS)}

    summary_rows: list[dict[str, Any]] = []
    grouped = results_df.groupby(["regime", "dataset", "n_train", "n_test", "method", "eps_total"], sort=False)
    for (regime, dataset, n_train, n_test, method, eps_total), grp in grouped:
        row: dict[str, Any] = {
            "regime": regime,
            "dataset": dataset,
            "n_train": int(n_train),
            "n_test": int(n_test),
            "method": method,
            "eps_total": float(eps_total),
            "num_seeds": len(grp),
            "eps_select": float(grp["eps_select"].iloc[0]),
            "eps_measure": float(grp["eps_measure"].iloc[0]),
            "real_ceiling_roc_auc": float(grp["real_ceiling_roc_auc"].iloc[0]),
            "real_ceiling_macro_f1": float(grp["real_ceiling_macro_f1"].iloc[0]),
            "real_ceiling_hgb_roc_auc": float(grp["real_ceiling_hgb_roc_auc"].iloc[0]),
            "real_ceiling_hgb_macro_f1": float(grp["real_ceiling_hgb_macro_f1"].iloc[0]),
        }
        for col in AGGREGATED_METRIC_COLS:
            row[f"{col}_mean"] = float(grp[col].mean())
            std_val = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
            row[f"{col}_std"] = std_val
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df["_r_ord"] = summary_df["regime"].map(regime_order)
    summary_df["_m_ord"] = summary_df["method"].map(method_order)
    summary_df = (
        summary_df.sort_values(["_r_ord", "eps_total", "_m_ord"])
        .drop(columns=["_r_ord", "_m_ord"])
        .reset_index(drop=True)
    )
    return summary_df


def run_benchmark(
    regimes: list[str],
    epsilons: list[float],
    seeds: list[int],
    output_dir: Path = RESULTS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute the full benchmark sweep and persist raw and aggregated CSVs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    total_runs = len(regimes) * len(epsilons) * len(METHOD_SPECS) * len(seeds)
    completed = 0

    for regime in regimes:
        bundle = _load_regime_bundle(regime)
        schema = bundle["schema"]
        private_train = bundle["private_train"]
        private_test = bundle["private_test"]
        ceiling = bundle["real_ceiling"]

        print(
            f"=== Running regime={regime} (n_train={len(private_train)}, "
            f"n_test={len(private_test)}, real_auc={ceiling['roc_auc']:.4f}) ===",
            flush=True,
        )

        for eps in epsilons:
            for method_label, base_method, select_frac in METHOD_SPECS:
                if base_method == "public_proxy":
                    privbayes_method = bundle["public_proxy_method"]
                    proxy_df = bundle["public_proxy_df"]
                elif base_method == "surrogate_llm":
                    privbayes_method = "surrogate_llm"
                    proxy_df = bundle["surrogate_llm_df"]
                else:
                    privbayes_method = base_method
                    proxy_df = None

                for seed in seeds:
                    t0 = time.perf_counter()
                    res = fit_and_sample_privbayes(
                        private_df=private_train,
                        schema=schema,
                        eps_total=float(eps),
                        method=privbayes_method,
                        seed=int(seed),
                        proxy_df=proxy_df,
                        select_frac=select_frac,
                    )
                    assert abs((res.eps_select + res.eps_measure) - float(eps)) < 1e-12
                    if base_method not in ("standard_privbayes",):
                        assert res.eps_select == 0.0

                    tvd_metrics = evaluate_marginal_fidelity(
                        real_df=private_train,
                        synth_df=res.synthetic_df,
                        schema=schema,
                    )
                    ml_metrics = evaluate_downstream_utility(
                        train_df=res.synthetic_df,
                        test_df=private_test,
                        schema=schema,
                        seed=int(seed),
                        precomputed_test=bundle["precomputed_test"],
                    )
                    dag_metrics = evaluate_dag_structure(
                        network=res.network,
                        private_df=private_train,
                        schema=schema,
                        pairwise_mi=bundle["pairwise_true_mi"],
                        reference_network=bundle["oracle_network"],
                    )
                    elapsed = time.perf_counter() - t0
                    completed += 1

                    rows.append(
                        {
                            "regime": regime,
                            "dataset": bundle["dataset"],
                            "n_train": len(private_train),
                            "n_test": len(private_test),
                            "method": method_label,
                            "privbayes_method": privbayes_method,
                            "select_frac": float(res.select_frac),
                            "eps_total": float(res.eps_total),
                            "eps_select": float(res.eps_select),
                            "eps_measure": float(res.eps_measure),
                            "seed": int(seed),
                            **tvd_metrics,
                            **ml_metrics,
                            "real_ceiling_roc_auc": float(ceiling["roc_auc"]),
                            "real_ceiling_macro_f1": float(ceiling["macro_f1"]),
                            "real_ceiling_hgb_roc_auc": float(ceiling["hgb_roc_auc"]),
                            "real_ceiling_hgb_macro_f1": float(ceiling["hgb_macro_f1"]),
                            **dag_metrics,
                            "elapsed_sec": float(elapsed),
                        }
                    )

            print(
                f"  [{regime}] eps={eps} complete ({completed}/{total_runs} runs)",
                flush=True,
            )

    results_df = pd.DataFrame(rows)
    if results_df.isna().any().any():
        bad_cols = results_df.columns[results_df.isna().any()].tolist()
        raise ValueError(f"NaNs detected in experiment_results.csv columns: {bad_cols}")

    summary_df = _summarize_results(results_df)
    if summary_df.isna().any().any():
        bad_cols = summary_df.columns[summary_df.isna().any()].tolist()
        raise ValueError(f"NaNs detected in summary_metrics.csv columns: {bad_cols}")

    results_path = output_dir / "experiment_results.csv"
    summary_path = output_dir / "summary_metrics.csv"
    results_df.to_csv(results_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print(f"Saved {len(results_df)} raw runs to {results_path}")
    print(f"Saved {len(summary_df)} summary rows to {summary_path}")
    return results_df, summary_df


def _print_summary_tables(summary_df: pd.DataFrame) -> None:
    """Print concise mean +/- std tables for 2-way TVD and downstream ROC-AUC."""
    for regime in summary_df["regime"].unique():
        sub = summary_df[summary_df["regime"] == regime]
        ceiling_auc = float(sub["real_ceiling_roc_auc"].iloc[0])
        print(f"\n=== {regime} (Real-Data Ceiling LR ROC-AUC = {ceiling_auc:.4f}) ===")
        eps_list = sorted(sub["eps_total"].unique())

        for metric_col, label in (
            ("mean_2way_tvd", "Mean 2-Way TVD (lower is better)"),
            ("roc_auc", "Downstream LR ROC-AUC (higher is better)"),
        ):
            print(f"-- {label} --")
            header = f"{'Method':<22} | " + " | ".join(f"eps={e:<5g}" for e in eps_list)
            print(header)
            print("-" * len(header))
            for method_label, _, _ in METHOD_SPECS:
                m_sub = sub[sub["method"] == method_label].set_index("eps_total")
                cells = [
                    f"{m_sub.loc[e, f'{metric_col}_mean']:.4f}+/-{m_sub.loc[e, f'{metric_col}_std']:.4f}"
                    if e in m_sub.index
                    else "N/A"
                    for e in eps_list
                ]
                print(f"{method_label:<22} | " + " | ".join(f"{c:<13}" for c in cells))


def main() -> None:
    """CLI entry point for running Phase 4 DP synthetic data benchmarks."""
    parser = argparse.ArgumentParser(
        description="Phase 4: Run PrivBayes zero-cost surrogate benchmark across regimes."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast 2-seed, 2-epsilon smoke test.",
    )
    mode_group.add_argument(
        "--full",
        action="store_true",
        help="Run the full 5-seed, 6-epsilon benchmark sweep (default).",
    )
    parser.add_argument(
        "--regime",
        choices=[*REGIMES, "all"],
        default="all",
        help="Which experimental regime to run (default: all).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit list of random seeds.",
    )
    parser.add_argument(
        "--epsilons",
        type=float,
        nargs="+",
        default=None,
        help="Optional explicit list of privacy budgets.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_DIR,
        help=f"Output directory for CSV results (default: {RESULTS_DIR}).",
    )
    args = parser.parse_args()

    regimes = list(REGIMES) if args.regime == "all" else [args.regime]
    if args.quick:
        epsilons = QUICK_EPSILONS if args.epsilons is None else args.epsilons
        seeds = QUICK_SEEDS if args.seeds is None else args.seeds
    else:
        epsilons = FULL_EPSILONS if args.epsilons is None else args.epsilons
        seeds = FULL_SEEDS if args.seeds is None else args.seeds

    _, summary_df = run_benchmark(
        regimes=regimes,
        epsilons=epsilons,
        seeds=seeds,
        output_dir=args.output_dir,
    )
    _print_summary_tables(summary_df)


if __name__ == "__main__":
    main()
