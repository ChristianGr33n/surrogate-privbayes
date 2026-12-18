"""Schema-only LLM and uniform surrogate generation (zero privacy leakage).

This module reads strictly from ``data/{dataset}/schema.json`` and never
accesses, imports, or computes statistics from any external split data.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from google import genai
from google.genai import types
from sklearn.metrics import mutual_info_score

from src.config import (
    DEFAULT_LLM_BATCH_SIZE,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_TEMPERATURE,
    DEFAULT_SEED,
    DEFAULT_SURROGATE_ROWS,
    PROJECT_ROOT,
    SUPPORTED_DATASETS,
    get_schema_path,
    get_surrogate_paths,
    validate_dataset_name,
)


def load_schema(dataset: str) -> dict[str, Any]:
    """Load the public domain schema JSON for ``dataset``."""
    validate_dataset_name(dataset)
    schema_path = get_schema_path(dataset)
    if not schema_path.exists():
        raise FileNotFoundError(
            f"Public schema not found at {schema_path}. Run Phase 1 schema export first."
        )
    return json.loads(schema_path.read_text(encoding="utf-8"))


def get_gemini_api_key(env_file: Path | None = None) -> str:
    """Retrieve ``GEMINI_API_KEY`` from environment variables or a local ``.env`` file.

    Raises ``RuntimeError`` with clear setup instructions if the key is missing.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        return api_key

    dotenv_path = env_file if env_file is not None else PROJECT_ROOT / ".env"
    if dotenv_path.exists():
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key_name, raw_val = line.split("=", 1)
            if key_name.strip() == "GEMINI_API_KEY":
                cleaned = raw_val.strip().strip('"').strip("'").strip()
                if cleaned:
                    return cleaned

    raise RuntimeError(
        "GEMINI_API_KEY is not set. Real Gemini API calls are required for LLM "
        "surrogate generation (no mock or hardcoded fallback is permitted). "
        'Set `export GEMINI_API_KEY="your-key"` in your shell or add '
        "`GEMINI_API_KEY=your-key` to `.env` at the project root."
    )


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True if ``exc`` represents an HTTP 429 or resource-exhausted error."""
    code = getattr(exc, "code", None)
    status_code = getattr(exc, "status_code", None)
    if code == 429 or status_code == 429:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("429", "resource_exhausted", "rate limit", "too many requests")
    )


def _parse_retry_delay_seconds(exc: Exception) -> float | None:
    """Extract server-advised retry delay in seconds from a Gemini error message."""
    msg = str(exc)
    patterns = (
        r'retryDelay["\']?\s*:\s*["\']?([0-9]+(?:\.[0-9]+)?)s',
        r"retry in\s+([0-9]+(?:\.[0-9]+)?)s",
    )
    for pattern in patterns:
        match = re.search(pattern, msg, flags=re.IGNORECASE)
        if match:
            return float(match.group(1))
    return None


def _is_transient_error(exc: Exception) -> bool:
    """Return True if ``exc`` represents a transient 5xx or network error."""
    code = getattr(exc, "code", None)
    status_code = getattr(exc, "status_code", None)
    if code in (500, 502, 503, 504) or status_code in (500, 502, 503, 504):
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "500",
            "502",
            "503",
            "504",
            "unavailable",
            "internal",
            "deadline_exceeded",
            "timed out",
            "connection",
        )
    )


def validate_and_filter_rows(
    rows: list[dict[str, Any]],
    schema: dict[str, Any],
) -> tuple[list[dict[str, str]], int]:
    """Validate candidate row dicts against ``schema`` and discard malformed rows."""
    col_specs = schema["columns"]
    required_cols = [col["name"] for col in col_specs]
    required_set = set(required_cols)
    allowed_by_col = {col["name"]: set(col["values"]) for col in col_specs}

    valid_rows: list[dict[str, str]] = []
    rejected = 0

    for item in rows:
        if not isinstance(item, dict) or set(item.keys()) != required_set:
            rejected += 1
            continue

        cleaned_row: dict[str, str] = {}
        is_valid = True
        for col_name in required_cols:
            raw_val = item[col_name]
            if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)):
                is_valid = False
                break
            str_val = str(raw_val).strip()
            if str_val not in allowed_by_col[col_name]:
                is_valid = False
                break
            cleaned_row[col_name] = str_val

        if is_valid:
            valid_rows.append(cleaned_row)
        else:
            rejected += 1

    return valid_rows, rejected


def validate_surrogate_dataframe(
    df: pd.DataFrame,
    schema: dict[str, Any],
) -> None:
    """Verify exact column ordering, zero NaNs, and 100% schema domain conformance."""
    expected_cols = [col["name"] for col in schema["columns"]]
    if list(df.columns) != expected_cols:
        raise ValueError(
            f"Surrogate columns {list(df.columns)} do not match schema {expected_cols}."
        )
    if df.isna().any().any():
        bad_cols = df.columns[df.isna().any()].tolist()
        raise ValueError(f"Surrogate DataFrame contains NaNs in columns: {bad_cols}")

    for col_spec in schema["columns"]:
        col_name = col_spec["name"]
        allowed = set(col_spec["values"])
        observed = set(df[col_name].astype(str).unique())
        unexpected = observed - allowed
        if unexpected:
            raise ValueError(
                f"Surrogate column '{col_name}' has out-of-domain values: {sorted(unexpected)}"
            )


def generate_uniform_surrogate(
    schema: dict[str, Any],
    n_rows: int = DEFAULT_SURROGATE_ROWS,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Generate an independent uniform baseline surrogate from ``schema``."""
    if n_rows <= 0:
        raise ValueError(f"n_rows must be positive, got {n_rows}.")

    rng = np.random.default_rng(seed)
    data: dict[str, list[str]] = {}
    for col_spec in schema["columns"]:
        values = np.asarray(col_spec["values"], dtype=object)
        sampled = rng.choice(values, size=n_rows, replace=True)
        data[col_spec["name"]] = [str(v) for v in sampled]

    df = pd.DataFrame(data)
    validate_surrogate_dataframe(df, schema)
    return df


def build_response_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Build a strict JSON Schema constraining Gemini output to valid domain values."""
    col_names = [col["name"] for col in schema["columns"]]
    row_properties = {
        col["name"]: {
            "type": "string",
            "enum": list(col["values"]),
        }
        for col in schema["columns"]
    }
    return {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": row_properties,
                    "required": col_names,
                },
            }
        },
        "required": ["rows"],
    }


def build_generation_prompt(
    schema: dict[str, Any],
    batch_size: int,
    batch_index: int,
    total_batches: int,
) -> tuple[str, str]:
    """Construct schema-only system instruction and user prompt for batch generation."""
    system_instruction = (
        "You are an expert demographic and statistical data synthesizer. "
        "Given only a public tabular schema, generate realistic, diverse synthetic "
        "individual records that reflect plausible real-world marginal distributions "
        "and inter-column joint dependencies (such as correlations among age, "
        "education, occupation, working hours, and income, or among age, health "
        "status, and functional mobility limitations). Do not sample attributes "
        "independently at random and do not repeat identical records. "
        "Every field value must strictly match one of the allowed enum strings."
    )

    columns_block = json.dumps(
        [
            {
                "name": col["name"],
                "description": col["description"],
                "dtype": col["dtype"],
                "allowed_values": col["values"],
            }
            for col in schema["columns"]
        ],
        indent=2,
    )

    user_prompt = (
        f"Dataset: {schema['dataset_name']}\n"
        f"Context: {schema['description']}\n"
        f"Target column: {schema['target_column']}\n\n"
        f"Schema columns and allowed discrete values:\n{columns_block}\n\n"
        f"Generate batch {batch_index} of {total_batches} containing exactly "
        f"{batch_size} realistic, mutually diverse individual records conforming "
        f"strictly to the allowed values above. Return JSON matching the required "
        f"object structure with key `rows`."
    )
    return system_instruction, user_prompt


def generate_llm_surrogate(
    schema: dict[str, Any],
    n_rows: int = DEFAULT_SURROGATE_ROWS,
    model: str = DEFAULT_LLM_MODEL,
    temperature: float = DEFAULT_LLM_TEMPERATURE,
    batch_size: int = DEFAULT_LLM_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
    max_retries_per_batch: int = 3,
    max_rate_limit_retries: int = 8,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate ``n_rows`` schema-validated surrogate rows using real Gemini API calls."""
    if n_rows <= 0:
        raise ValueError(f"n_rows must be positive, got {n_rows}.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    api_key = get_gemini_api_key()
    client = genai.Client(api_key=api_key)
    response_json_schema = build_response_json_schema(schema)
    col_names = [col["name"] for col in schema["columns"]]
    dataset_label = schema.get("dataset_name", "dataset")

    collected_rows: list[dict[str, str]] = []
    api_calls = 0
    total_attempted_rows = 0
    valid_rows_accepted = 0
    invalid_rows_rejected = 0

    estimated_batches = max(1, math.ceil(n_rows / batch_size))
    max_attempts = max(10, estimated_batches * 4)
    attempt = 0

    while len(collected_rows) < n_rows and attempt < max_attempts:
        attempt += 1
        remaining = n_rows - len(collected_rows)
        request_size = min(batch_size, max(remaining, min(batch_size, 10)))
        system_instruction, user_prompt = build_generation_prompt(
            schema=schema,
            batch_size=request_size,
            batch_index=attempt,
            total_batches=estimated_batches,
        )

        response = None
        last_exc: Exception | None = None
        rate_limit_attempt = 0
        transient_attempt = 0
        while True:
            try:
                api_calls += 1
                response = client.models.generate_content(
                    model=model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=temperature,
                        max_output_tokens=16384,
                        response_mime_type="application/json",
                        response_json_schema=response_json_schema,
                        seed=seed + attempt,
                    ),
                )
                last_exc = None
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if _is_rate_limit_error(exc):
                    rate_limit_attempt += 1
                    if rate_limit_attempt > max_rate_limit_retries:
                        break
                    parsed_delay = _parse_retry_delay_seconds(exc)
                    exp_wait = min(65.0, 5.0 * (2 ** (rate_limit_attempt - 1)))
                    wait_seconds = max(
                        (parsed_delay + 2.0) if parsed_delay is not None else 0.0,
                        exp_wait,
                    )
                    print(
                        f"[{dataset_label}/batch {attempt}] HTTP 429 rate limit hit "
                        f"(retry {rate_limit_attempt}/{max_rate_limit_retries}); "
                        f"sleeping {wait_seconds:.1f}s...",
                        flush=True,
                    )
                    time.sleep(wait_seconds)
                elif _is_transient_error(exc):
                    transient_attempt += 1
                    if transient_attempt > max_retries_per_batch:
                        break
                    wait_seconds = float(2 ** (transient_attempt - 1))
                    print(
                        f"[{dataset_label}/batch {attempt}] Transient API error "
                        f"(retry {transient_attempt}/{max_retries_per_batch}); "
                        f"sleeping {wait_seconds:.1f}s...",
                        flush=True,
                    )
                    time.sleep(wait_seconds)
                else:
                    raise RuntimeError(
                        f"Non-retryable Gemini API error for model '{model}': {exc}"
                    ) from exc

        if last_exc is not None or response is None:
            raise RuntimeError(
                f"Gemini API call failed after retries for model '{model}': {last_exc}"
            ) from last_exc

        raw_text = (response.text or "").strip()
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError:
            total_attempted_rows += request_size
            invalid_rows_rejected += request_size
            print(
                f"[{dataset_label}/batch {attempt}] Invalid JSON response; "
                f"collected {len(collected_rows)}/{n_rows} valid rows",
                flush=True,
            )
            continue

        candidate_rows: Any
        if isinstance(payload, dict):
            candidate_rows = payload.get("rows")
        elif isinstance(payload, list):
            candidate_rows = payload
        else:
            candidate_rows = None

        if not isinstance(candidate_rows, list):
            total_attempted_rows += request_size
            invalid_rows_rejected += request_size
            print(
                f"[{dataset_label}/batch {attempt}] Missing rows list; "
                f"collected {len(collected_rows)}/{n_rows} valid rows",
                flush=True,
            )
            continue

        total_attempted_rows += len(candidate_rows)
        valid_batch, rejected_count = validate_and_filter_rows(candidate_rows, schema)
        valid_rows_accepted += len(valid_batch)
        invalid_rows_rejected += rejected_count
        collected_rows.extend(valid_batch)
        print(
            f"[{dataset_label}/batch {attempt}] accepted {len(valid_batch)}/{len(candidate_rows)} "
            f"(total {min(len(collected_rows), n_rows)}/{n_rows})",
            flush=True,
        )

    if len(collected_rows) < n_rows:
        raise RuntimeError(
            f"Generated only {len(collected_rows)}/{n_rows} valid surrogate rows after "
            f"{attempt} attempts (rejected {invalid_rows_rejected}/{total_attempted_rows})."
        )

    df = pd.DataFrame(collected_rows[:n_rows], columns=col_names)
    validate_surrogate_dataframe(df, schema)

    rejection_rate = (
        invalid_rows_rejected / total_attempted_rows if total_attempted_rows > 0 else 0.0
    )
    stats = {
        "model": model,
        "temperature": temperature,
        "batch_size": batch_size,
        "seed": seed,
        "n_rows": n_rows,
        "api_calls": api_calls,
        "total_attempted_rows": total_attempted_rows,
        "valid_rows_accepted": valid_rows_accepted,
        "invalid_rows_rejected": invalid_rows_rejected,
        "invalid_row_rejection_rate": rejection_rate,
    }
    return df, stats


def compute_pairwise_mi(df: pd.DataFrame) -> dict[tuple[str, str], float]:
    """Compute empirical Mutual Information (nats) across all column pairs."""
    mi_by_pair: dict[tuple[str, str], float] = {}
    for col_a, col_b in itertools.combinations(df.columns, 2):
        score = float(mutual_info_score(df[col_a].astype(str), df[col_b].astype(str)))
        mi_by_pair[(col_a, col_b)] = score
    return mi_by_pair


def summarize_surrogate_mi(df: pd.DataFrame, top_k: int = 5) -> dict[str, Any]:
    """Summarize mean, max, and top-k pairwise Mutual Information on a surrogate table."""
    mi_by_pair = compute_pairwise_mi(df)
    values = list(mi_by_pair.values())
    sorted_pairs = sorted(mi_by_pair.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "num_pairs": len(values),
        "mean_pairwise_mi": float(np.mean(values)) if values else 0.0,
        "max_pairwise_mi": float(np.max(values)) if values else 0.0,
        "top_pairs": [
            {"col_a": pair[0], "col_b": pair[1], "mi": score}
            for pair, score in sorted_pairs[:top_k]
        ],
    }


def compute_unique_row_ratio(df: pd.DataFrame) -> float:
    """Return the fraction of unique rows in ``df``."""
    if len(df) == 0:
        return 0.0
    return float(len(df.drop_duplicates()) / len(df))


def _load_cached_llm_if_valid(
    llm_path: Path,
    meta_path: Path,
    schema: dict[str, Any],
    n_rows: int,
) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    """Return cached LLM surrogate DataFrame and metadata if complete and valid."""
    if not llm_path.exists() or not meta_path.exists():
        return None
    df = pd.read_csv(llm_path, keep_default_na=False)
    if len(df) != n_rows:
        return None
    validate_surrogate_dataframe(df, schema)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("n_rows") != n_rows:
        return None
    return df, meta


def _run_single_dataset_surrogate(
    dataset: str,
    n_rows: int = DEFAULT_SURROGATE_ROWS,
    model: str = DEFAULT_LLM_MODEL,
    temperature: float = DEFAULT_LLM_TEMPERATURE,
    batch_size: int = DEFAULT_LLM_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
    force: bool = False,
) -> dict[str, Any]:
    """Generate/load cached LLM and Uniform surrogates for one dataset."""
    schema = load_schema(dataset)
    paths = get_surrogate_paths(dataset)
    paths["llm"].parent.mkdir(parents=True, exist_ok=True)

    uniform_df = generate_uniform_surrogate(schema, n_rows=n_rows, seed=seed)
    uniform_df.to_csv(paths["uniform"], index=False)

    cached = None if force else _load_cached_llm_if_valid(
        paths["llm"], paths["meta"], schema, n_rows
    )
    if cached is not None:
        llm_df, meta = cached
        meta["from_cache"] = True
        return meta

    llm_df, gen_stats = generate_llm_surrogate(
        schema=schema,
        n_rows=n_rows,
        model=model,
        temperature=temperature,
        batch_size=batch_size,
        seed=seed,
    )
    llm_df.to_csv(paths["llm"], index=False)

    llm_mi = summarize_surrogate_mi(llm_df, top_k=5)
    uniform_mi = summarize_surrogate_mi(uniform_df, top_k=5)

    meta = {
        "dataset": dataset,
        "llm_csv_path": str(paths["llm"]),
        "uniform_csv_path": str(paths["uniform"]),
        **gen_stats,
        "unique_row_ratio_llm": compute_unique_row_ratio(llm_df),
        "unique_row_ratio_uniform": compute_unique_row_ratio(uniform_df),
        "mean_pairwise_mi_llm": llm_mi["mean_pairwise_mi"],
        "mean_pairwise_mi_uniform": uniform_mi["mean_pairwise_mi"],
        "top5_mi_pairs_llm": llm_mi["top_pairs"],
        "from_cache": False,
    }
    paths["meta"].write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def run_phase2_surrogate_pipeline(
    dataset: str = "all",
    n_rows: int = DEFAULT_SURROGATE_ROWS,
    model: str = DEFAULT_LLM_MODEL,
    temperature: float = DEFAULT_LLM_TEMPERATURE,
    batch_size: int = DEFAULT_LLM_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
    force: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run Phase 2 schema-only surrogate generation across requested datasets."""
    targets = list(SUPPORTED_DATASETS) if dataset == "all" else [validate_dataset_name(dataset)]
    return {
        name: _run_single_dataset_surrogate(
            dataset=name,
            n_rows=n_rows,
            model=model,
            temperature=temperature,
            batch_size=batch_size,
            seed=seed,
            force=force,
        )
        for name in targets
    }


def main() -> None:
    """CLI entry point for Phase 2 schema-only surrogate generation."""
    parser = argparse.ArgumentParser(
        description="Phase 2: Generate schema-only LLM and Uniform surrogate datasets."
    )
    parser.add_argument(
        "--dataset",
        choices=[*SUPPORTED_DATASETS, "all"],
        default="all",
        help="Target dataset (default: all).",
    )
    parser.add_argument(
        "--n-rows",
        type=int,
        default=DEFAULT_SURROGATE_ROWS,
        help=f"Number of surrogate rows to generate (default: {DEFAULT_SURROGATE_ROWS}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_LLM_MODEL,
        help=f"Gemini model identifier (default: {DEFAULT_LLM_MODEL}).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_LLM_TEMPERATURE,
        help=f"Sampling temperature (default: {DEFAULT_LLM_TEMPERATURE}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_LLM_BATCH_SIZE,
        help=f"Rows requested per Gemini API call (default: {DEFAULT_LLM_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate surrogates even if cached files already exist.",
    )
    args = parser.parse_args()

    results = run_phase2_surrogate_pipeline(
        dataset=args.dataset,
        n_rows=args.n_rows,
        model=args.model,
        temperature=args.temperature,
        batch_size=args.batch_size,
        seed=args.seed,
        force=args.force,
    )
    for name, meta in results.items():
        print(f"=== Surrogate Summary: {name} ===")
        print(f"  LLM CSV: {meta['llm_csv_path']} ({meta['n_rows']} rows)")
        print(f"  Model: {meta['model']} (temp={meta['temperature']}, batch={meta['batch_size']})")
        print(
            f"  Invalid-row rejection rate: {meta['invalid_row_rejection_rate'] * 100:.2f}% "
            f"({meta['invalid_rows_rejected']}/{meta['total_attempted_rows']})"
        )
        print(f"  Unique-row ratio (LLM): {meta['unique_row_ratio_llm'] * 100:.2f}%")
        print(
            f"  Mean pairwise MI: LLM={meta['mean_pairwise_mi_llm']:.5f} vs "
            f"Uniform={meta['mean_pairwise_mi_uniform']:.5f}"
        )
        print("  Top-5 MI pairs (LLM):")
        for pair in meta["top5_mi_pairs_llm"]:
            print(f"    - {pair['col_a']} <-> {pair['col_b']}: {pair['mi']:.5f}")


if __name__ == "__main__":
    main()
