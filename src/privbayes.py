"""Bounded-DP PrivBayes implementation with private, external, and random structure selection.

Implements PrivBayes (Zhang et al., 2017) under bounded (replacement)
differential privacy:
  - Private structure discovery via the Exponential Mechanism with the
    low-sensitivity score R(X, Pi) = 0.5 * ||P(X, Pi) - P(X)P(Pi)||_1
    (sensitivity 3/n, or 2/n when binary).
  - Zero-cost external structure discovery on proxy tables (e.g., schema-only
    LLM surrogates or public splits) at eps_select = 0.0.
  - Zero-cost random valid DAG baseline at eps_select = 0.0.
  - Laplace-noisy marginal measurement (count sensitivity 2) and ancestral
    sampling in topological order.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_SEED,
    SUPPORTED_DATASETS,
    get_schema_path,
    get_split_paths,
    get_surrogate_paths,
    validate_dataset_name,
)

SUPPORTED_METHODS: tuple[str, ...] = (
    "standard_privbayes",
    "surrogate_llm",
    "surrogate_random",
    "public_oracle",
    "public_traditional",
    "oracle_private",
)
ZERO_COST_METHODS: frozenset[str] = frozenset(
    {
        "surrogate_llm",
        "surrogate_random",
        "public_oracle",
        "public_traditional",
        "oracle_private",
    }
)

DEFAULT_MAX_DEGREE: int = 2
DEFAULT_MAX_PARENT_DOMAIN: int = 36
DEFAULT_MAX_CPT_CELLS: int = 300


@dataclass(frozen=True)
class BayesianNetwork:
    """Directed acyclic graph representing a PrivBayes factorization."""

    order: list[str]
    parents: dict[str, list[str]]
    edges: list[tuple[str, str]]

    def is_valid_dag(
        self,
        expected_columns: list[str],
        max_degree: int = DEFAULT_MAX_DEGREE,
    ) -> bool:
        """Verify acyclicity, full column coverage, degree cap, and edge consistency."""
        if len(self.order) != len(expected_columns):
            return False
        if len(set(self.order)) != len(expected_columns):
            return False
        if set(self.order) != set(expected_columns):
            return False
        if set(self.parents.keys()) != set(expected_columns):
            return False

        position = {col: idx for idx, col in enumerate(self.order)}
        reconstructed_edges: list[tuple[str, str]] = []
        for col in self.order:
            col_parents = self.parents[col]
            if len(col_parents) > max_degree:
                return False
            if len(set(col_parents)) != len(col_parents):
                return False
            for parent in col_parents:
                if parent == col or parent not in position:
                    return False
                if position[parent] >= position[col]:
                    return False
                reconstructed_edges.append((parent, col))

        return set(self.edges) == set(reconstructed_edges) and len(self.edges) == len(
            reconstructed_edges
        )


@dataclass
class PrivBayesResult:
    """Output bundle and exact privacy accounting metadata from a PrivBayes run."""

    synthetic_df: pd.DataFrame
    method: str
    eps_total: float
    eps_select: float
    eps_measure: float
    select_frac: float
    max_degree: int
    seed: int
    network: BayesianNetwork
    cpts: dict[str, np.ndarray]


def encode_dataframe(
    df: pd.DataFrame,
    schema: dict[str, Any],
) -> tuple[np.ndarray, list[str], list[int]]:
    """Encode a schema-conforming string DataFrame into integer index columns."""
    col_names = [col["name"] for col in schema["columns"]]
    domain_sizes = [len(col["values"]) for col in schema["columns"]]

    missing = [c for c in col_names if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing schema columns: {missing}")

    sub = df[col_names]
    if sub.isna().any().any():
        bad = sub.columns[sub.isna().any()].tolist()
        raise ValueError(f"DataFrame contains NaNs in columns: {bad}")

    encoded = np.empty((len(sub), len(col_names)), dtype=np.int64)
    for col_idx, col_spec in enumerate(schema["columns"]):
        col_name = col_spec["name"]
        value_to_code = {val: idx for idx, val in enumerate(col_spec["values"])}
        str_series = sub[col_name].astype(str)
        mapped = str_series.map(value_to_code)
        if mapped.isna().any():
            unexpected = sorted(set(str_series.unique()) - set(value_to_code.keys()))
            raise ValueError(
                f"Column '{col_name}' contains out-of-domain values: {unexpected}"
            )
        encoded[:, col_idx] = mapped.to_numpy(dtype=np.int64)

    return encoded, col_names, domain_sizes


def decode_dataframe(
    encoded: np.ndarray,
    schema: dict[str, Any],
) -> pd.DataFrame:
    """Decode an integer index matrix back into a string DataFrame matching ``schema``."""
    col_specs = schema["columns"]
    if encoded.shape[1] != len(col_specs):
        raise ValueError(
            f"Encoded column count {encoded.shape[1]} != schema count {len(col_specs)}."
        )

    data: dict[str, list[str]] = {}
    for col_idx, col_spec in enumerate(col_specs):
        values = col_spec["values"]
        codes = encoded[:, col_idx]
        data[col_spec["name"]] = [values[int(c)] for c in codes]
    return pd.DataFrame(data)


def _joint_parent_codes(
    encoded: np.ndarray,
    parent_indices: tuple[int, ...],
    domain_sizes: list[int],
) -> tuple[np.ndarray, int]:
    """Encode a tuple of parent columns into a single 1D state index array."""
    n_rows = encoded.shape[0]
    if not parent_indices:
        return np.zeros(n_rows, dtype=np.int64), 1

    pi_codes = np.zeros(n_rows, dtype=np.int64)
    pi_dom = 1
    for p_idx in parent_indices:
        card = domain_sizes[p_idx]
        pi_codes = pi_codes * card + encoded[:, p_idx]
        pi_dom *= card
    return pi_codes, pi_dom


def compute_r_score(
    x_codes: np.ndarray,
    pi_codes: np.ndarray,
    x_dom: int,
    pi_dom: int,
) -> float:
    """Compute Zhang et al.'s low-sensitivity dependence score R(X, Pi)."""
    n_rows = len(x_codes)
    if n_rows == 0 or pi_dom <= 1:
        return 0.0

    joint_idx = pi_codes * x_dom + x_codes
    joint_counts = np.bincount(joint_idx, minlength=pi_dom * x_dom).reshape(pi_dom, x_dom)
    p_joint = joint_counts.astype(np.float64) / float(n_rows)
    p_x = p_joint.sum(axis=0, keepdims=True)
    p_pi = p_joint.sum(axis=1, keepdims=True)
    return float(0.5 * np.abs(p_joint - p_pi * p_x).sum())


def compute_mi_score(
    x_codes: np.ndarray,
    pi_codes: np.ndarray,
    x_dom: int,
    pi_dom: int,
) -> float:
    """Compute discrete Mutual Information I(X; Pi) in nats."""
    n_rows = len(x_codes)
    if n_rows == 0 or pi_dom <= 1:
        return 0.0

    joint_idx = pi_codes * x_dom + x_codes
    joint_counts = np.bincount(joint_idx, minlength=pi_dom * x_dom).reshape(pi_dom, x_dom)
    p_joint = joint_counts.astype(np.float64) / float(n_rows)
    p_x = p_joint.sum(axis=0, keepdims=True)
    p_pi = p_joint.sum(axis=1, keepdims=True)
    denom = p_pi * p_x
    mask = p_joint > 0.0
    mi = float(np.sum(p_joint[mask] * np.log(p_joint[mask] / denom[mask])))
    return max(0.0, mi)


def compute_r_sensitivity(n_rows: int, is_binary: bool) -> float:
    """Return exact bounded-DP global sensitivity of R(X, Pi)."""
    if n_rows <= 0:
        raise ValueError(f"n_rows must be positive, got {n_rows}.")
    return (2.0 if is_binary else 3.0) / float(n_rows)


def maximal_valid_parent_sets(
    selected_indices: list[int],
    child_idx: int,
    domain_sizes: list[int],
    max_degree: int = DEFAULT_MAX_DEGREE,
    max_parent_domain: int = DEFAULT_MAX_PARENT_DOMAIN,
    max_cpt_cells: int = DEFAULT_MAX_CPT_CELLS,
) -> list[tuple[int, ...]]:
    """Return maximal parent tuples of size <= max_degree respecting CPT domain caps."""
    if not selected_indices or max_degree <= 0:
        return [()]

    max_r = min(max_degree, len(selected_indices))
    child_dom = domain_sizes[child_idx]
    accepted: list[tuple[int, ...]] = []
    accepted_sets: list[set[int]] = []

    for r in range(max_r, 0, -1):
        for subset in itertools.combinations(selected_indices, r):
            pi_dom = math.prod(domain_sizes[p] for p in subset)
            if pi_dom > max_parent_domain or child_dom * pi_dom > max_cpt_cells:
                continue
            subset_set = set(subset)
            if any(subset_set.issubset(larger) for larger in accepted_sets):
                continue
            accepted.append(tuple(sorted(subset)))
            accepted_sets.append(subset_set)

    return accepted if accepted else [()]


def _build_network_from_steps(
    col_names: list[str],
    root_idx: int,
    steps: list[tuple[int, tuple[int, ...]]],
) -> BayesianNetwork:
    """Assemble a ``BayesianNetwork`` from root index and ordered selection steps."""
    order = [col_names[root_idx]]
    parents: dict[str, list[str]] = {col_names[root_idx]: []}
    edges: list[tuple[str, str]] = []

    for child_idx, parent_indices in steps:
        child_name = col_names[child_idx]
        parent_names = [col_names[p] for p in parent_indices]
        order.append(child_name)
        parents[child_name] = parent_names
        for parent_name in parent_names:
            edges.append((parent_name, child_name))

    return BayesianNetwork(order=order, parents=parents, edges=edges)


def select_structure_private(
    private_df: pd.DataFrame,
    schema: dict[str, Any],
    eps_select: float,
    max_degree: int = DEFAULT_MAX_DEGREE,
    max_parent_domain: int = DEFAULT_MAX_PARENT_DOMAIN,
    max_cpt_cells: int = DEFAULT_MAX_CPT_CELLS,
    seed: int = DEFAULT_SEED,
) -> BayesianNetwork:
    """Privately select a Bayesian Network via the Exponential Mechanism on R(X, Pi)."""
    if eps_select <= 0.0:
        raise ValueError(f"eps_select must be positive for private selection, got {eps_select}.")

    encoded, col_names, domain_sizes = encode_dataframe(private_df, schema)
    n_rows, d = encoded.shape
    rng = np.random.default_rng(seed)

    root_idx = int(rng.integers(0, d))
    if d == 1:
        return _build_network_from_steps(col_names, root_idx, [])

    selected: list[int] = [root_idx]
    remaining: list[int] = [i for i in range(d) if i != root_idx]
    steps: list[tuple[int, tuple[int, ...]]] = []
    eps_step = eps_select / float(d - 1)

    for _ in range(d - 1):
        candidates: list[tuple[int, tuple[int, ...]]] = []
        scores: list[float] = []
        all_binary = True

        for child_idx in remaining:
            parent_sets = maximal_valid_parent_sets(
                selected_indices=selected,
                child_idx=child_idx,
                domain_sizes=domain_sizes,
                max_degree=max_degree,
                max_parent_domain=max_parent_domain,
                max_cpt_cells=max_cpt_cells,
            )
            x_codes = encoded[:, child_idx]
            x_dom = domain_sizes[child_idx]

            for parent_tuple in parent_sets:
                pi_codes, pi_dom = _joint_parent_codes(encoded, parent_tuple, domain_sizes)
                score = compute_r_score(x_codes, pi_codes, x_dom, pi_dom)
                is_binary_pair = (x_dom == 2) or (len(parent_tuple) > 0 and pi_dom == 2)
                if not is_binary_pair:
                    all_binary = False
                candidates.append((child_idx, parent_tuple))
                scores.append(score)

        delta_pool = compute_r_sensitivity(n_rows=n_rows, is_binary=all_binary)
        scores_arr = np.asarray(scores, dtype=np.float64)
        logits = (eps_step * scores_arr) / (2.0 * delta_pool)
        logits -= np.max(logits)
        weights = np.exp(logits)
        probs = weights / weights.sum()

        chosen_idx = int(rng.choice(len(candidates), p=probs))
        chosen_child, chosen_parents = candidates[chosen_idx]
        steps.append((chosen_child, chosen_parents))
        selected.append(chosen_child)
        remaining.remove(chosen_child)

    return _build_network_from_steps(col_names, root_idx, steps)


def select_structure_external(
    proxy_df: pd.DataFrame,
    schema: dict[str, Any],
    max_degree: int = DEFAULT_MAX_DEGREE,
    max_parent_domain: int = DEFAULT_MAX_PARENT_DOMAIN,
    max_cpt_cells: int = DEFAULT_MAX_CPT_CELLS,
    score_metric: str = "mi",
) -> BayesianNetwork:
    """Deterministically select a Bayesian Network strictly from a proxy DataFrame."""
    if score_metric not in ("mi", "r"):
        raise ValueError(f"Unsupported external score_metric '{score_metric}'.")

    encoded, col_names, domain_sizes = encode_dataframe(proxy_df, schema)
    d = encoded.shape[1]
    score_fn = compute_mi_score if score_metric == "mi" else compute_r_score

    # Pick root deterministically maximizing total pairwise dependence on proxy_df
    root_scores: list[tuple[float, str, int]] = []
    for i in range(d):
        total = 0.0
        for j in range(d):
            if i == j:
                continue
            total += score_fn(
                encoded[:, i],
                encoded[:, j],
                domain_sizes[i],
                domain_sizes[j],
            )
        root_scores.append((-total, col_names[i], i))
    root_scores.sort()
    root_idx = root_scores[0][2]

    if d == 1:
        return _build_network_from_steps(col_names, root_idx, [])

    selected: list[int] = [root_idx]
    remaining: list[int] = [i for i in range(d) if i != root_idx]
    steps: list[tuple[int, tuple[int, ...]]] = []

    for _ in range(d - 1):
        best_key: tuple[float, str, tuple[str, ...]] | None = None
        best_choice: tuple[int, tuple[int, ...]] | None = None

        for child_idx in remaining:
            parent_sets = maximal_valid_parent_sets(
                selected_indices=selected,
                child_idx=child_idx,
                domain_sizes=domain_sizes,
                max_degree=max_degree,
                max_parent_domain=max_parent_domain,
                max_cpt_cells=max_cpt_cells,
            )
            x_codes = encoded[:, child_idx]
            x_dom = domain_sizes[child_idx]

            for parent_tuple in parent_sets:
                pi_codes, pi_dom = _joint_parent_codes(encoded, parent_tuple, domain_sizes)
                score = score_fn(x_codes, pi_codes, x_dom, pi_dom)
                tie_key = (
                    -score,
                    col_names[child_idx],
                    tuple(col_names[p] for p in parent_tuple),
                )
                if best_key is None or tie_key < best_key:
                    best_key = tie_key
                    best_choice = (child_idx, parent_tuple)

        assert best_choice is not None
        chosen_child, chosen_parents = best_choice
        steps.append((chosen_child, chosen_parents))
        selected.append(chosen_child)
        remaining.remove(chosen_child)

    return _build_network_from_steps(col_names, root_idx, steps)


def select_structure_random(
    schema: dict[str, Any],
    max_degree: int = DEFAULT_MAX_DEGREE,
    max_parent_domain: int = DEFAULT_MAX_PARENT_DOMAIN,
    max_cpt_cells: int = DEFAULT_MAX_CPT_CELLS,
    seed: int = DEFAULT_SEED,
) -> BayesianNetwork:
    """Sample a random valid acyclic DAG respecting degree and CPT domain caps."""
    col_names = [col["name"] for col in schema["columns"]]
    domain_sizes = [len(col["values"]) for col in schema["columns"]]
    d = len(col_names)
    rng = np.random.default_rng(seed)

    perm = [int(i) for i in rng.permutation(d)]
    root_idx = perm[0]
    selected: list[int] = [root_idx]
    steps: list[tuple[int, tuple[int, ...]]] = []

    for child_idx in perm[1:]:
        parent_sets = maximal_valid_parent_sets(
            selected_indices=selected,
            child_idx=child_idx,
            domain_sizes=domain_sizes,
            max_degree=max_degree,
            max_parent_domain=max_parent_domain,
            max_cpt_cells=max_cpt_cells,
        )
        chosen_parents = parent_sets[int(rng.integers(0, len(parent_sets)))]
        steps.append((child_idx, chosen_parents))
        selected.append(child_idx)

    return _build_network_from_steps(col_names, root_idx, steps)


def measure_noisy_cpts(
    private_df: pd.DataFrame,
    schema: dict[str, Any],
    network: BayesianNetwork,
    eps_measure: float,
    seed: int = DEFAULT_SEED,
) -> dict[str, np.ndarray]:
    """Measure Laplace-noisy conditional probability tables under bounded DP (Delta_1 = 2)."""
    if eps_measure <= 0.0:
        raise ValueError(f"eps_measure must be positive, got {eps_measure}.")

    encoded, col_names, domain_sizes = encode_dataframe(private_df, schema)
    col_to_idx = {name: idx for idx, name in enumerate(col_names)}
    d = len(col_names)
    if not network.is_valid_dag(col_names, max_degree=max(len(v) for v in network.parents.values())):
        raise ValueError("Provided network is not a valid DAG for the schema.")

    eps_per_marginal = eps_measure / float(d)
    laplace_scale = 2.0 / eps_per_marginal
    rng = np.random.default_rng(seed)

    cpts: dict[str, np.ndarray] = {}
    for col_name in network.order:
        child_idx = col_to_idx[col_name]
        x_dom = domain_sizes[child_idx]
        parent_indices = tuple(col_to_idx[p] for p in network.parents[col_name])
        pi_codes, pi_dom = _joint_parent_codes(encoded, parent_indices, domain_sizes)

        joint_idx = pi_codes * x_dom + encoded[:, child_idx]
        counts = np.bincount(joint_idx, minlength=pi_dom * x_dom).reshape(pi_dom, x_dom)
        noisy = counts.astype(np.float64) + rng.laplace(
            loc=0.0, scale=laplace_scale, size=(pi_dom, x_dom)
        )
        noisy = np.maximum(noisy, 0.0)

        row_sums = noisy.sum(axis=1, keepdims=True)
        normalized = np.empty_like(noisy, dtype=np.float64)
        positive_rows = (row_sums[:, 0] > 0.0) & np.isfinite(row_sums[:, 0])
        normalized[positive_rows] = noisy[positive_rows] / row_sums[positive_rows]
        normalized[~positive_rows] = 1.0 / float(x_dom)
        cpts[col_name] = normalized

    return cpts


def sample_from_network(
    schema: dict[str, Any],
    network: BayesianNetwork,
    cpts: dict[str, np.ndarray],
    n_samples: int,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Generate ``n_samples`` synthetic rows via ancestral sampling in topological order."""
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}.")

    col_names = [col["name"] for col in schema["columns"]]
    domain_sizes = [len(col["values"]) for col in schema["columns"]]
    col_to_idx = {name: idx for idx, name in enumerate(col_names)}

    rng = np.random.default_rng(seed)
    sampled = np.empty((n_samples, len(col_names)), dtype=np.int64)

    for col_name in network.order:
        child_idx = col_to_idx[col_name]
        x_dom = domain_sizes[child_idx]
        parent_indices = tuple(col_to_idx[p] for p in network.parents[col_name])
        pi_codes, _ = _joint_parent_codes(sampled, parent_indices, domain_sizes)

        cpt = cpts[col_name]
        probs = cpt[pi_codes]
        cdf = np.cumsum(probs, axis=1)
        cdf[:, -1] = 1.0
        u = rng.random(n_samples)[:, None]
        draws = np.minimum((cdf <= u).sum(axis=1), x_dom - 1)
        sampled[:, child_idx] = draws

    return decode_dataframe(sampled, schema)


def fit_and_sample_privbayes(
    private_df: pd.DataFrame,
    schema: dict[str, Any],
    eps_total: float,
    method: str,
    seed: int = DEFAULT_SEED,
    proxy_df: pd.DataFrame | None = None,
    select_frac: float = 0.5,
    max_degree: int = DEFAULT_MAX_DEGREE,
    max_parent_domain: int = DEFAULT_MAX_PARENT_DOMAIN,
    max_cpt_cells: int = DEFAULT_MAX_CPT_CELLS,
    n_synth: int | None = None,
    external_score: str = "mi",
) -> PrivBayesResult:
    """Run Select, Measure, and Project stages with exact bounded-DP budget accounting."""
    if method not in SUPPORTED_METHODS:
        raise ValueError(
            f"Unsupported PrivBayes method '{method}'. Expected one of {SUPPORTED_METHODS}."
        )
    if eps_total <= 0.0:
        raise ValueError(f"eps_total must be positive, got {eps_total}.")

    if method == "standard_privbayes":
        if not (0.0 < select_frac < 1.0):
            raise ValueError(
                f"select_frac must be strictly in (0, 1) for standard_privbayes, got {select_frac}."
            )
        eps_select = float(select_frac * eps_total)
        eps_measure = float(eps_total - eps_select)
        assert eps_select > 0.0 and eps_measure > 0.0
    else:
        effective_select_frac = 0.0
        eps_select = 0.0
        eps_measure = float(eps_total)
        assert eps_select == 0.0
        assert eps_measure == float(eps_total)
        select_frac = effective_select_frac

    assert abs((eps_select + eps_measure) - float(eps_total)) < 1e-12

    master_rng = np.random.default_rng(seed)
    select_seed, measure_seed, sample_seed = (
        int(x) for x in master_rng.integers(0, 2**31 - 1, size=3)
    )

    if method == "standard_privbayes":
        network = select_structure_private(
            private_df=private_df,
            schema=schema,
            eps_select=eps_select,
            max_degree=max_degree,
            max_parent_domain=max_parent_domain,
            max_cpt_cells=max_cpt_cells,
            seed=select_seed,
        )
    elif method == "surrogate_random":
        network = select_structure_random(
            schema=schema,
            max_degree=max_degree,
            max_parent_domain=max_parent_domain,
            max_cpt_cells=max_cpt_cells,
            seed=select_seed,
        )
    elif method == "oracle_private":
        network = select_structure_external(
            proxy_df=private_df,
            schema=schema,
            max_degree=max_degree,
            max_parent_domain=max_parent_domain,
            max_cpt_cells=max_cpt_cells,
            score_metric=external_score,
        )
    else:
        if proxy_df is None:
            raise ValueError(f"Method '{method}' requires a non-None proxy_df.")
        network = select_structure_external(
            proxy_df=proxy_df,
            schema=schema,
            max_degree=max_degree,
            max_parent_domain=max_parent_domain,
            max_cpt_cells=max_cpt_cells,
            score_metric=external_score,
        )

    expected_cols = [col["name"] for col in schema["columns"]]
    assert network.is_valid_dag(expected_cols, max_degree=max_degree)

    cpts = measure_noisy_cpts(
        private_df=private_df,
        schema=schema,
        network=network,
        eps_measure=eps_measure,
        seed=measure_seed,
    )
    target_rows = len(private_df) if n_synth is None else n_synth
    synthetic_df = sample_from_network(
        schema=schema,
        network=network,
        cpts=cpts,
        n_samples=target_rows,
        seed=sample_seed,
    )

    return PrivBayesResult(
        synthetic_df=synthetic_df,
        method=method,
        eps_total=float(eps_total),
        eps_select=eps_select,
        eps_measure=eps_measure,
        select_frac=float(select_frac),
        max_degree=max_degree,
        seed=seed,
        network=network,
        cpts=cpts,
    )


def _run_smoke_for_dataset(dataset: str, eps: float, seed: int) -> None:
    """Run a quick Phase 3 smoke test on one dataset and print learned DAGs."""
    validate_dataset_name(dataset)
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

    runs = [
        ("surrogate_llm", llm_df, 0.0),
        (public_method, public_df, 0.0),
        ("standard_privbayes", None, 0.5),
    ]
    print(f"=== PrivBayes Smoke Test: {dataset} (n={len(private_df)}, eps={eps}, seed={seed}) ===")
    for method_name, proxy, select_frac in runs:
        res = fit_and_sample_privbayes(
            private_df=private_df,
            schema=schema,
            eps_total=eps,
            method=method_name,
            seed=seed,
            proxy_df=proxy,
            select_frac=select_frac,
        )
        print(
            f"  Method: {res.method} | eps_total={res.eps_total:.4f} "
            f"(eps_select={res.eps_select:.4f}, eps_measure={res.eps_measure:.4f}) | "
            f"synth_shape={res.synthetic_df.shape}"
        )
        print(f"    order: {res.network.order}")
        print(f"    edges ({len(res.network.edges)}): {res.network.edges}")


def main() -> None:
    """CLI smoke-test entry point for Phase 3 PrivBayes verification."""
    parser = argparse.ArgumentParser(
        description="Phase 3: Run bounded-DP PrivBayes smoke test on Adult and EDAD."
    )
    parser.add_argument(
        "--dataset",
        choices=[*SUPPORTED_DATASETS, "all"],
        default="all",
        help="Target dataset (default: all).",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=1.0,
        help="Total privacy budget epsilon (default: 1.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED}).",
    )
    args = parser.parse_args()

    targets = list(SUPPORTED_DATASETS) if args.dataset == "all" else [args.dataset]
    for name in targets:
        _run_smoke_for_dataset(name, eps=args.eps, seed=args.seed)


if __name__ == "__main__":
    main()
