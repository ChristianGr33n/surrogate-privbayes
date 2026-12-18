"""Phase 1 unit tests parameterized across Adult and EDAD datasets."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.config import (
    ADULT_RAW_COLUMNS,
    DATA_DIR,
    DEFAULT_SEED,
    EDAD_RAW_COLUMNS,
    PRIVATE_TEST_SIZE,
    PRIVATE_TRAIN_SIZE,
    PRIVATE_TRAIN_SMALL_SIZE,
    SUPPORTED_DATASETS,
    get_raw_dir,
    get_schema_path,
    get_split_paths,
)
from src.data import (
    build_public_schema,
    compute_domain_size,
    compute_max_cardinality,
    export_schema,
    load_raw_adult,
    load_raw_edad,
    preprocess_adult,
    preprocess_edad,
    split_adult_dataset,
    split_edad_dataset,
    validate_dataframe_against_schema,
)


def _iter_json_keys_and_values(obj: Any) -> tuple[list[str], list[Any]]:
    """Recursively collect all keys and scalar leaf values from a JSON object."""
    keys: list[str] = []
    values: list[Any] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.append(str(k))
            sub_k, sub_v = _iter_json_keys_and_values(v)
            keys.extend(sub_k)
            values.extend(sub_v)
    elif isinstance(obj, list):
        for item in obj:
            sub_k, sub_v = _iter_json_keys_and_values(item)
            keys.extend(sub_k)
            values.extend(sub_v)
    else:
        values.append(obj)
    return keys, values


def _make_splits_for_dataset(dataset: str, seed: int) -> dict[str, pd.DataFrame]:
    """Load raw data, preprocess, and split for the requested ``dataset``."""
    if dataset == "adult":
        raw_df = load_raw_adult(get_raw_dir("adult"))
        processed = preprocess_adult(raw_df)
        return split_adult_dataset(processed, seed=seed)
    raw_private, raw_public = load_raw_edad(get_raw_dir("edad"))
    processed_private = preprocess_edad(raw_private)
    processed_public = preprocess_edad(raw_public)
    return split_edad_dataset(processed_private, processed_public, seed=seed)


@pytest.mark.parametrize("dataset", SUPPORTED_DATASETS)
def test_split_reproducibility_and_global_rng_isolation(dataset: str) -> None:
    """Same seed produces identical splits without mutating global np.random state."""
    np.random.seed(999)
    state_before = np.random.get_state()

    splits_a = _make_splits_for_dataset(dataset, seed=DEFAULT_SEED)
    splits_b = _make_splits_for_dataset(dataset, seed=DEFAULT_SEED)

    state_after = np.random.get_state()
    assert state_before[0] == state_after[0]
    assert np.array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]

    assert splits_a.keys() == splits_b.keys()
    for split_name in splits_a:
        pd.testing.assert_frame_equal(splits_a[split_name], splits_b[split_name])

    splits_other = _make_splits_for_dataset(dataset, seed=DEFAULT_SEED + 1)
    assert not splits_a["private_train"].index.equals(splits_other["private_train"].index)


@pytest.mark.parametrize("dataset", SUPPORTED_DATASETS)
def test_zero_row_overlap_and_split_sizes(dataset: str) -> None:
    """Private splits are pairwise disjoint with 0% overlap and expected row counts."""
    splits = _make_splits_for_dataset(dataset, seed=DEFAULT_SEED)

    idx_train = set(splits["private_train"].index)
    idx_test = set(splits["private_test"].index)
    assert idx_train.isdisjoint(idx_test)

    if dataset == "adult":
        idx_small = set(splits["private_train_small"].index)
        idx_oracle = set(splits["public_oracle"].index)

        assert len(splits["private_train"]) == PRIVATE_TRAIN_SIZE
        assert len(splits["private_train_small"]) == PRIVATE_TRAIN_SMALL_SIZE
        assert len(splits["private_test"]) == PRIVATE_TEST_SIZE
        assert len(idx_train) + len(idx_test) + len(idx_oracle) == 48_842

        assert idx_train.isdisjoint(idx_oracle)
        assert idx_test.isdisjoint(idx_oracle)
        assert idx_small.issubset(idx_train)
        assert idx_small.isdisjoint(idx_test)
        assert idx_small.isdisjoint(idx_oracle)
    else:
        assert len(splits["private_train"]) == 1_175
        assert len(splits["private_test"]) == 294
        assert len(idx_train) + len(idx_test) == 1_469
        assert len(splits["public_traditional"]) == 1_469


@pytest.mark.parametrize("dataset", SUPPORTED_DATASETS)
def test_saved_split_csvs_domain_conformance_and_no_nans(dataset: str) -> None:
    """Exported CSV splits exist, have zero NaNs, and conform 100% to schema.json."""
    schema_path = get_schema_path(dataset)
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    expected_cols = [col["name"] for col in schema["columns"]]

    expected_sizes = (
        {
            "private_train": PRIVATE_TRAIN_SIZE,
            "private_train_small": PRIVATE_TRAIN_SMALL_SIZE,
            "private_test": PRIVATE_TEST_SIZE,
            "public_oracle": 13_842,
        }
        if dataset == "adult"
        else {
            "private_train": 1_175,
            "private_test": 294,
            "public_traditional": 1_469,
        }
    )

    split_paths = get_split_paths(dataset)
    assert set(split_paths.keys()) == set(expected_sizes.keys())

    for split_name, path in split_paths.items():
        assert path.exists(), f"Missing exported split CSV: {path}"
        df_default = pd.read_csv(path)
        df_strict = pd.read_csv(path, keep_default_na=False)

        assert list(df_default.columns) == expected_cols
        assert list(df_strict.columns) == expected_cols
        assert not df_default.isna().any().any(), f"NaNs found in {path}"
        assert not df_strict.isna().any().any(), f"NaNs found in {path}"
        assert len(df_strict) == expected_sizes[split_name]

        validate_dataframe_against_schema(df_strict, schema)


@pytest.mark.parametrize("dataset", SUPPORTED_DATASETS)
def test_zero_leakage_schema_export(dataset: str, tmp_path: Path) -> None:
    """schema.json depends on zero private data and contains zero private statistics."""
    isolated_schema_path = tmp_path / "schema.json"
    export_schema(dataset, isolated_schema_path)

    schema_path = get_schema_path(dataset)
    assert schema_path.exists()
    assert isolated_schema_path.read_text(encoding="utf-8") == schema_path.read_text(
        encoding="utf-8"
    )

    schema_text = schema_path.read_text(encoding="utf-8")
    schema = json.loads(schema_text)

    assert set(schema.keys()) == {"dataset_name", "description", "target_column", "columns"}

    if dataset == "adult":
        assert len(schema["columns"]) == 13
        assert compute_max_cardinality(schema) == 8
        assert compute_domain_size(schema) == 298_598_400
    else:
        assert len(schema["columns"]) == 11
        assert compute_max_cardinality(schema) == 19
        assert compute_domain_size(schema) == 2_188_800
        assert schema["target_column"] == "MOVI_21_1"

    for col in schema["columns"]:
        assert set(col.keys()) == {"name", "description", "dtype", "values"}
        assert isinstance(col["values"], list) and len(col["values"]) >= 2

    all_keys, all_values = _iter_json_keys_and_values(schema)
    forbidden_tokens = {
        "count",
        "freq",
        "mean",
        "std",
        "median",
        "quantile",
        "min",
        "max",
        "n_rows",
        "row_count",
        "distribution",
        "marginal",
        "proportion",
        "sample",
        "private",
    }
    for key in all_keys:
        lower_key = key.lower()
        for token in forbidden_tokens:
            assert token not in lower_key, f"Forbidden key token '{token}' found in '{key}'"

    for val in all_values:
        assert not isinstance(val, (int, float)), (
            f"Unexpected numeric metadata value in schema.json: {val!r}"
        )

    for split_count_str in (
        "48842",
        "25000",
        "13842",
        "10000",
        "1500",
        "1469",
        "1175",
        "294",
    ):
        assert not re.search(rf"(?<!\d){split_count_str}(?!\d)", schema_text), (
            f"Split row count '{split_count_str}' leaked into {schema_path}"
        )


def test_adult_preprocessing_edge_cases_and_bin_boundaries() -> None:
    """Synthetic Adult edge cases map deterministically into schema bounds with zero NaNs."""
    rows = [
        [
            17,
            "?",
            100000,
            "Preschool",
            1,
            "Never-married",
            "?",
            "Own-child",
            "White",
            "Female",
            0,
            0,
            1,
            "Unknown-Country-XYZ",
            "<=50K.",
        ],
        [
            25,
            "Federal-gov",
            200000,
            "Bachelors",
            13,
            "Married-civ-spouse",
            "Exec-managerial",
            "Husband",
            "Black",
            "Male",
            1,
            1,
            34,
            "Holand-Netherlands",
            ">50K.",
        ],
        [
            65,
            "Local-gov",
            300000,
            "HS-grad",
            9,
            "Divorced",
            "Prof-specialty",
            "Not-in-family",
            "Asian-Pac-Islander",
            "Male",
            4999,
            1999,
            35,
            "Trinadad&Tobago",
            "<=50K",
        ],
        [
            120,
            "Without-pay",
            400000,
            "Doctorate",
            16,
            "Widowed",
            "Handlers-cleaners",
            "Unmarried",
            "Other",
            "Female",
            5000,
            2000,
            40,
            "Hong",
            ">50K",
        ],
        [
            44,
            "Self-emp-inc",
            500000,
            "Some-college",
            10,
            "Separated",
            "Tech-support",
            "Wife",
            "Amer-Indian-Eskimo",
            "Female",
            15000,
            5000,
            41,
            "South",
            "<=50K",
        ],
        [
            55,
            "Unseen-Workclass",
            600000,
            "Prof-school",
            15,
            "Married-AF-spouse",
            "Unseen-Occ",
            "Other-relative",
            "White",
            "Male",
            99999,
            0,
            56,
            None,
            ">50K",
        ],
    ]
    synthetic_raw = pd.DataFrame(rows, columns=ADULT_RAW_COLUMNS)
    processed = preprocess_adult(synthetic_raw)
    validate_dataframe_against_schema(processed, build_public_schema("adult"))

    assert processed["age"].tolist() == ["17-24", "25-34", "65+", "65+", "35-44", "55-64"]
    assert processed["capital_gain"].tolist() == ["Zero", "Low", "Low", "Medium", "High", "High"]
    assert processed["capital_loss"].tolist() == ["Zero", "Low", "Low", "High", "High", "Zero"]
    assert processed["hours_per_week"].tolist() == [
        "Part-time",
        "Part-time",
        "Full-time",
        "Full-time",
        "Overtime",
        "Heavy-overtime",
    ]
    assert processed["workclass"].tolist() == [
        "Unknown",
        "Government",
        "Government",
        "Without-pay-or-Never",
        "Self-emp-inc",
        "Unknown",
    ]
    assert processed["native_country"].tolist() == [
        "Other-Unknown",
        "Europe",
        "Latin-America",
        "Asia",
        "Other-Unknown",
        "Other-Unknown",
    ]
    assert processed["income"].tolist() == ["<=50K", ">50K", "<=50K", ">50K", "<=50K", ">50K"]


def test_edad_preprocessing_codebook_and_invalid_code_rejection() -> None:
    """EDAD codebook decoding handles valid codes cleanly and rejects invalid inputs."""
    valid_rows = [
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [19, 2, 6, 5, 3, 8, 5, 2, 2, 2, 2],
    ]
    valid_df = pd.DataFrame(valid_rows, columns=EDAD_RAW_COLUMNS)
    processed = preprocess_edad(valid_df)
    validate_dataframe_against_schema(processed, build_public_schema("edad"))

    assert processed.iloc[0].tolist() == [
        "Andalucia",
        "Male",
        "0-15 years",
        "Single",
        "Spanish",
        "Cannot read or write",
        "Very good",
        "Yes",
        "Yes",
        "Yes",
        "Yes",
    ]
    assert processed.iloc[1].tolist() == [
        "Melilla",
        "Female",
        "80+ years",
        "Divorced",
        "Double nationality",
        "University studies",
        "Very poor",
        "No",
        "No",
        "No",
        "No",
    ]

    invalid_code_df = pd.DataFrame(
        [[20, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]],
        columns=EDAD_RAW_COLUMNS,
    )
    with pytest.raises(ValueError, match="unrecognized codebook values"):
        preprocess_edad(invalid_code_df)

    missing_val_df = pd.DataFrame(
        [[1, 1, None, 1, 1, 1, 1, 1, 1, 1, 1]],
        columns=EDAD_RAW_COLUMNS,
    )
    with pytest.raises(ValueError, match="missing values"):
        preprocess_edad(missing_val_df)


def test_no_stale_flat_data_files() -> None:
    """Old flat data/*.csv and data/schema.json files are cleaned up after migration."""
    for stale_name in (
        "schema.json",
        "private_train.csv",
        "private_train_small.csv",
        "private_test.csv",
        "public_oracle.csv",
    ):
        assert not (DATA_DIR / stale_name).exists(), f"Stale flat file remains: {stale_name}"
