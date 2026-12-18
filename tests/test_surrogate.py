"""Phase 2 unit tests for schema-only LLM and Uniform surrogate generation."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import (
    DEFAULT_SEED,
    PROJECT_ROOT,
    SUPPORTED_DATASETS,
    get_surrogate_paths,
)
from src.surrogate import (
    _is_rate_limit_error,
    _parse_retry_delay_seconds,
    compute_unique_row_ratio,
    generate_uniform_surrogate,
    get_gemini_api_key,
    load_schema,
    summarize_surrogate_mi,
    validate_and_filter_rows,
    validate_surrogate_dataframe,
)


def test_surrogate_source_zero_leakage() -> None:
    """src/surrogate.py must never import src.data or reference private/public split files."""
    surrogate_path = PROJECT_ROOT / "src" / "surrogate.py"
    source_text = surrogate_path.read_text(encoding="utf-8")
    tree = ast.parse(source_text)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "src.data" and not alias.name.startswith("src.data."), (
                    f"Forbidden import '{alias.name}' in src/surrogate.py"
                )
        elif isinstance(node, ast.ImportFrom):
            module_name = node.module or ""
            assert module_name != "src.data" and module_name != "data", (
                f"Forbidden from-import '{module_name}' in src/surrogate.py"
            )
            for alias in node.names:
                assert alias.name != "data" and alias.name != "get_split_paths", (
                    f"Forbidden imported symbol '{alias.name}' in src/surrogate.py"
                )

    forbidden_tokens = (
        "private_train",
        "private_test",
        "private_train_small",
        "public_oracle",
        "public_traditional",
        "get_split_paths",
        "adult.data",
        "adult.test",
        "2023.csv",
        "2020.csv",
    )
    for token in forbidden_tokens:
        assert token not in source_text, (
            f"Forbidden private/split reference '{token}' found in src/surrogate.py"
        )


def test_missing_api_key_raises_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Missing GEMINI_API_KEY raises RuntimeError cleanly without mock fallback."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        get_gemini_api_key(env_file=tmp_path / ".env")


def test_dotenv_loading_parses_gemini_api_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """get_gemini_api_key loads quoted GEMINI_API_KEY cleanly from .env."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text('GEMINI_API_KEY="test-key-123"\n', encoding="utf-8")
    assert get_gemini_api_key(env_file=env_file) == "test-key-123"


def test_rate_limit_detection_and_retry_delay_parsing() -> None:
    """HTTP 429 rate-limit detection and server retryDelay parsing behave accurately."""

    class FakeRateLimitError(Exception):
        code = 429

    class FakeAuthError(Exception):
        code = 401

    exc_429 = FakeRateLimitError('RESOURCE_EXHAUSTED: Please retry in 35.5s (retryDelay": "42s")')
    assert _is_rate_limit_error(exc_429) is True
    assert _is_rate_limit_error(RuntimeError("429 Too Many Requests")) is True
    assert _is_rate_limit_error(FakeAuthError("Unauthorized")) is False
    assert _parse_retry_delay_seconds(RuntimeError('{"retryDelay": "42s"}')) == 42.0
    assert _parse_retry_delay_seconds(RuntimeError("Please retry in 35.5s")) == 35.5
    assert _parse_retry_delay_seconds(RuntimeError("generic error")) is None


@pytest.mark.parametrize("dataset", SUPPORTED_DATASETS)
def test_validate_and_filter_rows_discards_invalid(dataset: str) -> None:
    """Schema validator accepts valid rows and rejects malformed or out-of-domain rows."""
    schema = load_schema(dataset)
    valid_row = {col["name"]: col["values"][0] for col in schema["columns"]}

    bad_domain_row = dict(valid_row)
    bad_domain_row[schema["columns"][0]["name"]] = "__INVALID_CATEGORY__"

    missing_col_row = dict(valid_row)
    missing_col_row.pop(schema["columns"][-1]["name"])

    none_val_row = dict(valid_row)
    none_val_row[schema["columns"][1]["name"]] = None

    nan_val_row = dict(valid_row)
    nan_val_row[schema["columns"][1]["name"]] = float("nan")

    candidates = [
        valid_row,
        bad_domain_row,
        missing_col_row,
        none_val_row,
        nan_val_row,
        "not-a-dict",  # type: ignore[list-item]
    ]
    accepted, rejected = validate_and_filter_rows(candidates, schema)
    assert len(accepted) == 1
    assert accepted[0] == valid_row
    assert rejected == 5


@pytest.mark.parametrize("dataset", SUPPORTED_DATASETS)
def test_uniform_surrogate_reproducibility_and_domain(dataset: str) -> None:
    """Uniform surrogate is deterministic by seed, schema-valid, and RNG-isolated."""
    schema = load_schema(dataset)

    np.random.seed(1234)
    state_before = np.random.get_state()

    df_a = generate_uniform_surrogate(schema, n_rows=200, seed=DEFAULT_SEED)
    df_b = generate_uniform_surrogate(schema, n_rows=200, seed=DEFAULT_SEED)
    df_other = generate_uniform_surrogate(schema, n_rows=200, seed=DEFAULT_SEED + 1)

    state_after = np.random.get_state()
    assert state_before[0] == state_after[0]
    assert np.array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]

    pd.testing.assert_frame_equal(df_a, df_b)
    assert not df_a.equals(df_other)
    validate_surrogate_dataframe(df_a, schema)


@pytest.mark.parametrize("dataset", SUPPORTED_DATASETS)
def test_cached_surrogates_conformance_and_joint_structure(dataset: str) -> None:
    """Cached LLM and Uniform surrogates conform to schema and capture joint MI."""
    schema = load_schema(dataset)
    paths = get_surrogate_paths(dataset)

    assert paths["llm"].exists(), f"Missing LLM surrogate CSV: {paths['llm']}"
    assert paths["uniform"].exists(), f"Missing Uniform surrogate CSV: {paths['uniform']}"
    assert paths["meta"].exists(), f"Missing surrogate metadata JSON: {paths['meta']}"

    meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
    for key in ("model", "temperature", "batch_size", "invalid_row_rejection_rate", "n_rows"):
        assert key in meta, f"Missing '{key}' in {paths['meta']}"

    expected_rows = int(meta["n_rows"])
    assert expected_rows > 0

    llm_default = pd.read_csv(paths["llm"])
    llm_df = pd.read_csv(paths["llm"], keep_default_na=False)
    uniform_default = pd.read_csv(paths["uniform"])
    uniform_df = pd.read_csv(paths["uniform"], keep_default_na=False)

    assert not llm_default.isna().any().any()
    assert not uniform_default.isna().any().any()
    assert len(llm_df) == expected_rows
    assert len(uniform_df) == expected_rows

    validate_surrogate_dataframe(llm_df, schema)
    validate_surrogate_dataframe(uniform_df, schema)

    unique_ratio = compute_unique_row_ratio(llm_df)
    assert unique_ratio > 0.25, f"LLM surrogate collapsed to duplicates: {unique_ratio:.3f}"

    llm_mi = summarize_surrogate_mi(llm_df)["mean_pairwise_mi"]
    uniform_mi = summarize_surrogate_mi(uniform_df)["mean_pairwise_mi"]
    assert llm_mi > 2.0 * uniform_mi, (
        f"LLM mean MI ({llm_mi:.5f}) did not exceed 2x Uniform ({uniform_mi:.5f})"
    )
    assert llm_mi > uniform_mi + 0.02, (
        f"LLM mean MI ({llm_mi:.5f}) did not exceed Uniform + 0.02 ({uniform_mi + 0.02:.5f})"
    )
