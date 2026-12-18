"""Multi-dataset loading, public discretization, deterministic splitting, and schema export.

All discretization boundaries and schema metadata are fixed strictly from
public domain rules in ``src/config.py`` so that exported ``schema.json`` files
leak zero private statistics, empirical bounds, or row counts.
"""

from __future__ import annotations

import argparse
import json
import math
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ADULT_DATA_URL,
    ADULT_PUBLIC_SCHEMA_COLUMNS,
    ADULT_RAW_COLUMNS,
    ADULT_TEST_URL,
    CATEGORICAL_FALLBACKS,
    CATEGORICAL_MAPPINGS,
    DATASET_SCHEMA_METADATA,
    DEFAULT_SEED,
    EDAD_CODEBOOK_MAPPINGS,
    EDAD_METADATA_URL,
    EDAD_PRIVATE_2023_URL,
    EDAD_PRIVATE_TRAIN_FRACTION,
    EDAD_PUBLIC_2020_URL,
    EDAD_PUBLIC_SCHEMA_COLUMNS,
    EDAD_RAW_COLUMNS,
    NUMERIC_BIN_SPECS,
    PRIVATE_TEST_SIZE,
    PRIVATE_TRAIN_SIZE,
    PRIVATE_TRAIN_SMALL_SIZE,
    SUPPORTED_DATASETS,
    get_raw_dir,
    get_schema_path,
    get_split_paths,
    validate_dataset_name,
)


def _download_file(url: str, destination: Path, timeout: int = 30) -> None:
    """Download a single file from ``url`` to ``destination``."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "dp-surrogate-structure/0.1"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        content = response.read()
    destination.write_bytes(content)


def download_raw_adult(
    raw_dir: Path | None = None,
    force: bool = False,
) -> tuple[Path, Path]:
    """Download raw UCI Adult train and test files if not already cached."""
    target_dir = raw_dir if raw_dir is not None else get_raw_dir("adult")
    target_dir.mkdir(parents=True, exist_ok=True)
    data_path = target_dir / "adult.data"
    test_path = target_dir / "adult.test"

    if force or not data_path.exists():
        _download_file(ADULT_DATA_URL, data_path)
    if force or not test_path.exists():
        _download_file(ADULT_TEST_URL, test_path)

    return data_path, test_path


def download_raw_edad(
    raw_dir: Path | None = None,
    force: bool = False,
) -> tuple[Path, Path, Path]:
    """Download official EDAD 2023/2020 CSVs and metadata JSON if not cached."""
    target_dir = raw_dir if raw_dir is not None else get_raw_dir("edad")
    target_dir.mkdir(parents=True, exist_ok=True)
    private_2023_path = target_dir / "2023.csv"
    public_2020_path = target_dir / "2020.csv"
    metadata_path = target_dir / "metadata.json"

    if force or not private_2023_path.exists():
        _download_file(EDAD_PRIVATE_2023_URL, private_2023_path)
    if force or not public_2020_path.exists():
        _download_file(EDAD_PUBLIC_2020_URL, public_2020_path)
    if force or not metadata_path.exists():
        _download_file(EDAD_METADATA_URL, metadata_path)

    return private_2023_path, public_2020_path, metadata_path


def load_raw_adult(raw_dir: Path | None = None) -> pd.DataFrame:
    """Load and concatenate raw UCI Adult train and test CSV files."""
    target_dir = raw_dir if raw_dir is not None else get_raw_dir("adult")
    data_path = target_dir / "adult.data"
    test_path = target_dir / "adult.test"
    if not data_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Raw UCI Adult files not found in {target_dir}. Run download_raw_adult() first."
        )

    train_raw = pd.read_csv(
        data_path,
        header=None,
        names=ADULT_RAW_COLUMNS,
        skipinitialspace=True,
        skip_blank_lines=True,
        na_values=[],
        keep_default_na=False,
    )
    test_raw = pd.read_csv(
        test_path,
        header=None,
        names=ADULT_RAW_COLUMNS,
        skiprows=1,
        skipinitialspace=True,
        skip_blank_lines=True,
        na_values=[],
        keep_default_na=False,
    )

    combined = pd.concat([train_raw, test_raw], ignore_index=True)
    combined = combined.dropna(how="all").reset_index(drop=True)

    for col in combined.columns:
        if combined[col].dtype == object or pd.api.types.is_string_dtype(combined[col]):
            combined[col] = combined[col].astype(str).str.strip()
    combined["income"] = combined["income"].str.rstrip(".")

    return combined


def load_raw_edad(raw_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load official EDAD 2023 (private) and 2020 (traditional public) CSVs."""
    target_dir = raw_dir if raw_dir is not None else get_raw_dir("edad")
    private_path = target_dir / "2023.csv"
    public_path = target_dir / "2020.csv"
    if not private_path.exists() or not public_path.exists():
        raise FileNotFoundError(
            f"Raw EDAD files not found in {target_dir}. Run download_raw_edad() first."
        )

    private_df = pd.read_csv(private_path, na_values=[], keep_default_na=False)
    public_df = pd.read_csv(public_path, na_values=[], keep_default_na=False)

    for name, df in (("2023.csv", private_df), ("2020.csv", public_df)):
        if list(df.columns) != EDAD_RAW_COLUMNS:
            raise ValueError(
                f"EDAD {name} columns {list(df.columns)} do not match expected {EDAD_RAW_COLUMNS}."
            )
        for col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    return private_df, public_df


def preprocess_adult(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Discretize and normalize raw UCI Adult data using public domain rules."""
    schema_columns = [col["name"] for col in ADULT_PUBLIC_SCHEMA_COLUMNS]
    processed = pd.DataFrame(index=raw_df.index)

    for col_name, (edges, right_inclusive, labels) in NUMERIC_BIN_SPECS.items():
        numeric_series = pd.to_numeric(raw_df[col_name], errors="coerce")
        if numeric_series.isna().any():
            raise ValueError(f"Column '{col_name}' contains non-numeric or missing values.")
        binned = pd.cut(
            numeric_series,
            bins=edges,
            labels=labels,
            right=right_inclusive,
            include_lowest=True,
        )
        if binned.isna().any():
            raise ValueError(f"Column '{col_name}' produced NaNs after public binning.")
        processed[col_name] = binned.astype(str)

    for col_name, mapping in CATEGORICAL_MAPPINGS.items():
        fallback = CATEGORICAL_FALLBACKS[col_name]
        cleaned = raw_df[col_name].fillna("?").astype(str).str.strip()
        if col_name == "income":
            cleaned = cleaned.str.rstrip(".")
        mapped = cleaned.map(mapping).fillna(fallback)
        processed[col_name] = mapped.astype(str)

    processed = processed[schema_columns].copy()
    validate_dataframe_against_schema(processed, build_public_schema("adult"))
    return processed


def preprocess_edad(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Decode raw EDAD integer survey codes into English labels from the public codebook."""
    schema_columns = [col["name"] for col in EDAD_PUBLIC_SCHEMA_COLUMNS]
    if list(raw_df.columns) != schema_columns:
        raise ValueError(
            f"Raw EDAD columns {list(raw_df.columns)} do not match schema columns {schema_columns}."
        )

    processed = pd.DataFrame(index=raw_df.index)
    for col_name in schema_columns:
        series = raw_df[col_name]
        if series.isna().any():
            raise ValueError(f"EDAD column '{col_name}' contains missing values.")

        normalized_codes = series.astype(str).str.strip()
        # Handle float-like string representations such as "1.0" safely if numeric
        normalized_codes = normalized_codes.str.replace(r"^(\d+)\.0$", r"\1", regex=True)

        mapping = EDAD_CODEBOOK_MAPPINGS[col_name]
        unknown_codes = set(normalized_codes.unique()) - set(mapping.keys())
        if unknown_codes:
            raise ValueError(
                f"EDAD column '{col_name}' contains unrecognized codebook values: "
                f"{sorted(unknown_codes)}"
            )
        processed[col_name] = normalized_codes.map(mapping).astype(str)

    processed = processed[schema_columns].copy()
    validate_dataframe_against_schema(processed, build_public_schema("edad"))
    return processed


def split_adult_dataset(
    df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
    private_train_size: int = PRIVATE_TRAIN_SIZE,
    private_train_small_size: int = PRIVATE_TRAIN_SMALL_SIZE,
    private_test_size: int = PRIVATE_TEST_SIZE,
) -> dict[str, pd.DataFrame]:
    """Deterministically split Adult dataset into disjoint train, test, and oracle sets.

    Preserves original DataFrame indices so split disjointness can be audited.
    Uses a local ``np.random.default_rng(seed)`` without mutating global RNG state.
    """
    n_total = len(df)
    if private_train_size + private_test_size >= n_total:
        raise ValueError(
            f"Requested train ({private_train_size}) + test ({private_test_size}) "
            f"leaves no rows for public_oracle out of {n_total} rows."
        )
    if private_train_small_size > private_train_size:
        raise ValueError(
            f"private_train_small_size ({private_train_small_size}) cannot exceed "
            f"private_train_size ({private_train_size})."
        )

    rng = np.random.default_rng(seed)
    permuted_positions = rng.permutation(n_total)

    train_pos = permuted_positions[:private_train_size]
    test_pos = permuted_positions[
        private_train_size : private_train_size + private_test_size
    ]
    oracle_pos = permuted_positions[private_train_size + private_test_size :]
    small_train_pos = train_pos[:private_train_small_size]

    return {
        "private_train": df.iloc[train_pos].copy(),
        "private_train_small": df.iloc[small_train_pos].copy(),
        "private_test": df.iloc[test_pos].copy(),
        "public_oracle": df.iloc[oracle_pos].copy(),
    }


def split_edad_dataset(
    private_df: pd.DataFrame,
    public_df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
    train_fraction: float = EDAD_PRIVATE_TRAIN_FRACTION,
) -> dict[str, pd.DataFrame]:
    """Deterministically split EDAD 2023 into train/test and retain full 2020 public split.

    Preserves original DataFrame indices so 2023 train/test disjointness can be audited.
    Uses a local ``np.random.default_rng(seed)`` without mutating global RNG state.
    """
    if not (0.0 < train_fraction < 1.0):
        raise ValueError(f"train_fraction must be in (0, 1), got {train_fraction}.")

    n_private = len(private_df)
    n_train = int(n_private * train_fraction)
    if n_train <= 0 or n_train >= n_private:
        raise ValueError(
            f"Invalid split sizes for EDAD: n_train={n_train}, n_private={n_private}."
        )

    rng = np.random.default_rng(seed)
    permuted_positions = rng.permutation(n_private)

    train_pos = permuted_positions[:n_train]
    test_pos = permuted_positions[n_train:]

    return {
        "private_train": private_df.iloc[train_pos].copy(),
        "private_test": private_df.iloc[test_pos].copy(),
        "public_traditional": public_df.copy(),
    }


def build_public_schema(dataset: str = "adult") -> dict[str, Any]:
    """Construct the zero-leakage public schema strictly from public metadata."""
    validate_dataset_name(dataset)
    meta = DATASET_SCHEMA_METADATA[dataset]
    columns = [
        {
            "name": col["name"],
            "description": col["description"],
            "dtype": col["dtype"],
            "values": list(col["values"]),
        }
        for col in meta["columns"]
    ]
    return {
        "dataset_name": meta["dataset_name"],
        "description": meta["description"],
        "target_column": meta["target_column"],
        "columns": columns,
    }


def export_schema(
    dataset: str = "adult",
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Write the zero-leakage public schema JSON for ``dataset``."""
    schema = build_public_schema(dataset)
    destination = output_path if output_path is not None else get_schema_path(dataset)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    return schema


def compute_domain_size(schema: dict[str, Any]) -> int:
    """Compute the total discrete domain size (product of column cardinalities)."""
    return math.prod(len(col["values"]) for col in schema["columns"])


def compute_max_cardinality(schema: dict[str, Any]) -> int:
    """Return the maximum category count across all columns in ``schema``."""
    return max(len(col["values"]) for col in schema["columns"])


def validate_dataframe_against_schema(
    df: pd.DataFrame,
    schema: dict[str, Any],
) -> None:
    """Verify that every column exists, has zero NaNs, and falls inside the schema domain."""
    expected_cols = [col["name"] for col in schema["columns"]]
    if list(df.columns) != expected_cols:
        raise ValueError(
            f"DataFrame columns {list(df.columns)} do not match schema columns {expected_cols}."
        )
    if df.isna().any().any():
        bad_cols = df.columns[df.isna().any()].tolist()
        raise ValueError(f"DataFrame contains NaN values in columns: {bad_cols}")

    for col_spec in schema["columns"]:
        col_name = col_spec["name"]
        allowed = set(col_spec["values"])
        observed = set(df[col_name].astype(str).unique())
        unexpected = observed - allowed
        if unexpected:
            raise ValueError(
                f"Column '{col_name}' contains out-of-domain values: {sorted(unexpected)}"
            )


def _run_single_dataset_pipeline(
    dataset: str,
    seed: int = DEFAULT_SEED,
    download_only: bool = False,
) -> dict[str, Any]:
    """Execute download, schema export, preprocessing, and splitting for one dataset."""
    validate_dataset_name(dataset)

    if dataset == "adult":
        download_raw_adult()
    else:
        download_raw_edad()

    schema = export_schema(dataset=dataset)
    result: dict[str, Any] = {
        "dataset": dataset,
        "schema_path": str(get_schema_path(dataset)),
        "schema": schema,
        "num_columns": len(schema["columns"]),
        "max_cardinality": compute_max_cardinality(schema),
        "domain_size": compute_domain_size(schema),
        "splits": {},
    }
    if download_only:
        return result

    if dataset == "adult":
        raw_df = load_raw_adult()
        processed_df = preprocess_adult(raw_df)
        splits = split_adult_dataset(processed_df, seed=seed)
        result["total_private_rows"] = len(processed_df)
    else:
        raw_private_df, raw_public_df = load_raw_edad()
        processed_private = preprocess_edad(raw_private_df)
        processed_public = preprocess_edad(raw_public_df)
        splits = split_edad_dataset(processed_private, processed_public, seed=seed)
        result["total_private_rows"] = len(processed_private)

    split_paths = get_split_paths(dataset)
    for split_name, split_df in splits.items():
        path = split_paths[split_name]
        path.parent.mkdir(parents=True, exist_ok=True)
        split_df.to_csv(path, index=False)

    result["splits"] = {name: len(split_df) for name, split_df in splits.items()}
    return result


def run_phase1_pipeline(
    dataset: str = "all",
    seed: int = DEFAULT_SEED,
    download_only: bool = False,
) -> dict[str, dict[str, Any]]:
    """Execute the Phase 1 pipeline for ``adult``, ``edad``, or ``all``."""
    targets = list(SUPPORTED_DATASETS) if dataset == "all" else [validate_dataset_name(dataset)]
    return {
        name: _run_single_dataset_pipeline(name, seed=seed, download_only=download_only)
        for name in targets
    }


def main() -> None:
    """CLI entry point for Phase 1 multi-dataset preprocessing and schema export."""
    parser = argparse.ArgumentParser(
        description="Phase 1: Download datasets, export public schemas, and create deterministic splits."
    )
    parser.add_argument(
        "--dataset",
        choices=[*SUPPORTED_DATASETS, "all"],
        default="all",
        help="Which dataset to process (default: all).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for deterministic dataset splits (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Only download raw files and export schema.json without creating splits.",
    )
    args = parser.parse_args()

    summaries = run_phase1_pipeline(
        dataset=args.dataset,
        seed=args.seed,
        download_only=args.download_only,
    )
    for name, summary in summaries.items():
        print(f"=== Dataset: {name} ===")
        print(f"Schema exported to {summary['schema_path']}")
        print(
            f"Columns: {summary['num_columns']} | "
            f"Max cardinality: {summary['max_cardinality']} | "
            f"Domain size (prod |D_i|): {summary['domain_size']:,}"
        )
        if summary["splits"]:
            for split_name, count in summary["splits"].items():
                print(f"  - {split_name}: {count:,} rows")


if __name__ == "__main__":
    main()
