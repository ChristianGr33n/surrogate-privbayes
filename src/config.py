"""Public domain configuration and constants for Phase 1 multi-dataset pipeline.

All schema definitions, bin edges, and category mappings in this module
are derived strictly from public domain knowledge (US Census / labor
categories for UCI Adult; INE Spanish Disability Survey codebook for EDAD),
never from private data statistics or empirical quantiles.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Supported datasets and directory roots
SUPPORTED_DATASETS: tuple[str, ...] = ("adult", "edad")

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
PLOTS_DIR: Path = PROJECT_ROOT / "plots"


def validate_dataset_name(dataset: str) -> str:
    """Validate that ``dataset`` is a supported dataset identifier."""
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unsupported dataset '{dataset}'. Expected one of {SUPPORTED_DATASETS}."
        )
    return dataset


def get_dataset_dir(dataset: str) -> Path:
    """Return the processed data directory for ``dataset``."""
    validate_dataset_name(dataset)
    return DATA_DIR / dataset


def get_raw_dir(dataset: str) -> Path:
    """Return the raw cached data directory for ``dataset``."""
    validate_dataset_name(dataset)
    return RAW_DATA_DIR / dataset


def get_schema_path(dataset: str) -> Path:
    """Return the exported public schema JSON path for ``dataset``."""
    return get_dataset_dir(dataset) / "schema.json"


def get_split_paths(dataset: str) -> dict[str, Path]:
    """Return the mapping of split names to CSV output paths for ``dataset``."""
    dataset_dir = get_dataset_dir(dataset)
    if dataset == "adult":
        return {
            "private_train": dataset_dir / "private_train.csv",
            "private_train_small": dataset_dir / "private_train_small.csv",
            "private_test": dataset_dir / "private_test.csv",
            "public_oracle": dataset_dir / "public_oracle.csv",
        }
    return {
        "private_train": dataset_dir / "private_train.csv",
        "private_test": dataset_dir / "private_test.csv",
        "public_traditional": dataset_dir / "public_traditional.csv",
    }


def get_surrogate_paths(dataset: str) -> dict[str, Path]:
    """Return the surrogate CSV and metadata cache paths for ``dataset``."""
    dataset_dir = get_dataset_dir(dataset)
    return {
        "llm": dataset_dir / "surrogate_llm.csv",
        "uniform": dataset_dir / "surrogate_uniform.csv",
        "meta": dataset_dir / "surrogate_meta.json",
    }


# Deterministic seed and split sizes
DEFAULT_SEED: int = 42
PRIVATE_TRAIN_SIZE: int = 25_000
PRIVATE_TRAIN_SMALL_SIZE: int = 1_500
PRIVATE_TEST_SIZE: int = 10_000
EDAD_PRIVATE_TRAIN_FRACTION: float = 0.8

# Phase 2 schema-only surrogate generation defaults
DEFAULT_SURROGATE_ROWS: int = 1_000
DEFAULT_LLM_MODEL: str = "gemini-3.5-flash-lite"
DEFAULT_LLM_TEMPERATURE: float = 1.0
DEFAULT_LLM_BATCH_SIZE: int = 50

# UCI Adult raw source URLs and 15 raw columns
ADULT_DATA_URL: str = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
)
ADULT_TEST_URL: str = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test"
)
ADULT_RAW_COLUMNS: list[str] = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]

# Public domain metadata for the 13 discretized Adult columns (drops fnlwgt and education_num)
ADULT_PUBLIC_SCHEMA_COLUMNS: list[dict[str, Any]] = [
    {
        "name": "age",
        "description": "Age bracket of the individual in years (17-24, 25-34, 35-44, 45-54, 55-64, 65+).",
        "dtype": "ordinal",
        "values": ["17-24", "25-34", "35-44", "45-54", "55-64", "65+"],
    },
    {
        "name": "workclass",
        "description": "Broad employment sector or class of worker.",
        "dtype": "categorical",
        "values": [
            "Private",
            "Self-emp-not-inc",
            "Self-emp-inc",
            "Government",
            "Without-pay-or-Never",
            "Unknown",
        ],
    },
    {
        "name": "education",
        "description": "Highest educational attainment level.",
        "dtype": "ordinal",
        "values": [
            "Less-than-HS",
            "HS-grad",
            "Some-college-or-Assoc",
            "Bachelors",
            "Masters",
            "Doctorate-or-Prof",
        ],
    },
    {
        "name": "marital_status",
        "description": "Marital status category.",
        "dtype": "categorical",
        "values": [
            "Married",
            "Never-married",
            "Divorced",
            "Separated",
            "Widowed",
        ],
    },
    {
        "name": "occupation",
        "description": "Grouped occupational role category.",
        "dtype": "categorical",
        "values": [
            "Exec-Managerial",
            "Prof-Tech",
            "Sales",
            "Admin-Clerical",
            "Craft-Machine-Transport",
            "Service-Protective",
            "Farming-Handlers",
            "Unknown",
        ],
    },
    {
        "name": "relationship",
        "description": "Role of the individual within the household.",
        "dtype": "categorical",
        "values": [
            "Husband",
            "Wife",
            "Own-child",
            "Not-in-family",
            "Unmarried",
            "Other-relative",
        ],
    },
    {
        "name": "race",
        "description": "Self-reported racial category.",
        "dtype": "categorical",
        "values": [
            "White",
            "Black",
            "Asian-Pac-Islander",
            "Amer-Indian-Eskimo",
            "Other",
        ],
    },
    {
        "name": "sex",
        "description": "Biological sex.",
        "dtype": "categorical",
        "values": ["Male", "Female"],
    },
    {
        "name": "capital_gain",
        "description": "Annual capital gains bracket in USD: Zero (0), Low (1-4999), Medium (5000-14999), High (15000+).",
        "dtype": "ordinal",
        "values": ["Zero", "Low", "Medium", "High"],
    },
    {
        "name": "capital_loss",
        "description": "Annual capital losses bracket in USD: Zero (0), Low (1-1999), High (2000+).",
        "dtype": "ordinal",
        "values": ["Zero", "Low", "High"],
    },
    {
        "name": "hours_per_week",
        "description": "Weekly working hours bracket: Part-time (<35), Full-time (35-40), Overtime (41-55), Heavy-overtime (56+).",
        "dtype": "ordinal",
        "values": ["Part-time", "Full-time", "Overtime", "Heavy-overtime"],
    },
    {
        "name": "native_country",
        "description": "Country or geographic region of origin.",
        "dtype": "categorical",
        "values": [
            "United-States",
            "North-America-Other",
            "Latin-America",
            "Europe",
            "Asia",
            "Other-Unknown",
        ],
    },
    {
        "name": "income",
        "description": "Target annual income indicator (<=50K or >50K USD).",
        "dtype": "categorical",
        "values": ["<=50K", ">50K"],
    },
]

# Fixed public numeric binning specifications for Adult: (edges, right_inclusive, labels)
NUMERIC_BIN_SPECS: dict[str, tuple[list[float], bool, list[str]]] = {
    "age": (
        [float("-inf"), 25.0, 35.0, 45.0, 55.0, 65.0, float("inf")],
        False,
        ["17-24", "25-34", "35-44", "45-54", "55-64", "65+"],
    ),
    "capital_gain": (
        [float("-inf"), 0.0, 4999.0, 14999.0, float("inf")],
        True,
        ["Zero", "Low", "Medium", "High"],
    ),
    "capital_loss": (
        [float("-inf"), 0.0, 1999.0, float("inf")],
        True,
        ["Zero", "Low", "High"],
    ),
    "hours_per_week": (
        [float("-inf"), 34.0, 40.0, 55.0, float("inf")],
        True,
        ["Part-time", "Full-time", "Overtime", "Heavy-overtime"],
    ),
}

# Deterministic public mappings for Adult categorical columns
CATEGORICAL_MAPPINGS: dict[str, dict[str, str]] = {
    "workclass": {
        "Private": "Private",
        "Self-emp-not-inc": "Self-emp-not-inc",
        "Self-emp-inc": "Self-emp-inc",
        "Federal-gov": "Government",
        "Local-gov": "Government",
        "State-gov": "Government",
        "Without-pay": "Without-pay-or-Never",
        "Never-worked": "Without-pay-or-Never",
        "?": "Unknown",
    },
    "education": {
        "Preschool": "Less-than-HS",
        "1st-4th": "Less-than-HS",
        "5th-6th": "Less-than-HS",
        "7th-8th": "Less-than-HS",
        "9th": "Less-than-HS",
        "10th": "Less-than-HS",
        "11th": "Less-than-HS",
        "12th": "Less-than-HS",
        "HS-grad": "HS-grad",
        "Some-college": "Some-college-or-Assoc",
        "Assoc-voc": "Some-college-or-Assoc",
        "Assoc-acdm": "Some-college-or-Assoc",
        "Bachelors": "Bachelors",
        "Masters": "Masters",
        "Doctorate": "Doctorate-or-Prof",
        "Prof-school": "Doctorate-or-Prof",
    },
    "marital_status": {
        "Married-civ-spouse": "Married",
        "Married-AF-spouse": "Married",
        "Married-spouse-absent": "Married",
        "Never-married": "Never-married",
        "Divorced": "Divorced",
        "Separated": "Separated",
        "Widowed": "Widowed",
    },
    "occupation": {
        "Exec-managerial": "Exec-Managerial",
        "Prof-specialty": "Prof-Tech",
        "Tech-support": "Prof-Tech",
        "Sales": "Sales",
        "Adm-clerical": "Admin-Clerical",
        "Craft-repair": "Craft-Machine-Transport",
        "Machine-op-inspct": "Craft-Machine-Transport",
        "Transport-moving": "Craft-Machine-Transport",
        "Other-service": "Service-Protective",
        "Protective-serv": "Service-Protective",
        "Priv-house-serv": "Service-Protective",
        "Armed-Forces": "Service-Protective",
        "Farming-fishing": "Farming-Handlers",
        "Handlers-cleaners": "Farming-Handlers",
        "?": "Unknown",
    },
    "relationship": {
        "Husband": "Husband",
        "Wife": "Wife",
        "Own-child": "Own-child",
        "Not-in-family": "Not-in-family",
        "Unmarried": "Unmarried",
        "Other-relative": "Other-relative",
    },
    "race": {
        "White": "White",
        "Black": "Black",
        "Asian-Pac-Islander": "Asian-Pac-Islander",
        "Amer-Indian-Eskimo": "Amer-Indian-Eskimo",
        "Other": "Other",
    },
    "sex": {
        "Male": "Male",
        "Female": "Female",
    },
    "native_country": {
        "United-States": "United-States",
        "Outlying-US(Guam-USVI-etc)": "United-States",
        "Canada": "North-America-Other",
        "Mexico": "Latin-America",
        "Puerto-Rico": "Latin-America",
        "Cuba": "Latin-America",
        "Jamaica": "Latin-America",
        "Dominican-Republic": "Latin-America",
        "Haiti": "Latin-America",
        "Guatemala": "Latin-America",
        "Honduras": "Latin-America",
        "El-Salvador": "Latin-America",
        "Nicaragua": "Latin-America",
        "Columbia": "Latin-America",
        "Ecuador": "Latin-America",
        "Peru": "Latin-America",
        "Trinadad&Tobago": "Latin-America",
        "England": "Europe",
        "Germany": "Europe",
        "Italy": "Europe",
        "Poland": "Europe",
        "Portugal": "Europe",
        "France": "Europe",
        "Greece": "Europe",
        "Ireland": "Europe",
        "Scotland": "Europe",
        "Hungary": "Europe",
        "Yugoslavia": "Europe",
        "Holand-Netherlands": "Europe",
        "India": "Asia",
        "Philippines": "Asia",
        "China": "Asia",
        "Japan": "Asia",
        "Vietnam": "Asia",
        "Taiwan": "Asia",
        "Iran": "Asia",
        "Thailand": "Asia",
        "Cambodia": "Asia",
        "Laos": "Asia",
        "Hong": "Asia",
        "South": "Other-Unknown",
        "?": "Other-Unknown",
    },
    "income": {
        "<=50K": "<=50K",
        "<=50K.": "<=50K",
        ">50K": ">50K",
        ">50K.": ">50K",
    },
}

CATEGORICAL_FALLBACKS: dict[str, str] = {
    "workclass": "Unknown",
    "education": "HS-grad",
    "marital_status": "Never-married",
    "occupation": "Unknown",
    "relationship": "Other-relative",
    "race": "Other",
    "sex": "Male",
    "native_country": "Other-Unknown",
    "income": "<=50K",
}

# Official EDAD source URLs from shlomihod/surrogate-public-data
EDAD_PRIVATE_2023_URL: str = (
    "https://raw.githubusercontent.com/shlomihod/surrogate-public-data/main/"
    "ydnpd/datasets/data/edad/2023.csv"
)
EDAD_PUBLIC_2020_URL: str = (
    "https://raw.githubusercontent.com/shlomihod/surrogate-public-data/main/"
    "ydnpd/datasets/data/edad/2020.csv"
)
EDAD_METADATA_URL: str = (
    "https://raw.githubusercontent.com/shlomihod/surrogate-public-data/main/"
    "ydnpd/datasets/data/edad/metadata.json"
)

EDAD_RAW_COLUMNS: list[str] = [
    "CCAA",
    "SEXO",
    "EDAD",
    "ECIVIL",
    "NACIO",
    "ESTUDIO",
    "D_1",
    "VISI_2_1",
    "MOVI_21_1",
    "MOVI_22_1",
    "MOVI_25_1",
]

# Public domain metadata for the 11 EDAD columns (official INE / Hod et al. codebook)
EDAD_PUBLIC_SCHEMA_COLUMNS: list[dict[str, Any]] = [
    {
        "name": "CCAA",
        "description": "Autonomous Community of Spain (CCAA): Spanish autonomous community or autonomous city of residence.",
        "dtype": "categorical",
        "values": [
            "Andalucia",
            "Aragon",
            "Principado de Asturias",
            "Illes Balears",
            "Canarias",
            "Cantabria",
            "Castilla y Leon",
            "Castilla-La Mancha",
            "Cataluna",
            "Comunitat Valenciana",
            "Extremadura",
            "Galicia",
            "Comunidad de Madrid",
            "Region de Murcia",
            "Comunidad Foral de Navarra",
            "Pais Vasco",
            "La Rioja",
            "Ceuta",
            "Melilla",
        ],
    },
    {
        "name": "SEXO",
        "description": "Sex (SEXO): Sex of the surveyed person with a disability.",
        "dtype": "categorical",
        "values": ["Male", "Female"],
    },
    {
        "name": "EDAD",
        "description": "Age Group (EDAD): Age bracket of the surveyed person with a disability.",
        "dtype": "ordinal",
        "values": [
            "0-15 years",
            "16-34 years",
            "35-49 years",
            "50-64 years",
            "65-80 years",
            "80+ years",
        ],
    },
    {
        "name": "ECIVIL",
        "description": "Marital Status (ECIVIL): Legal marital status of the surveyed person.",
        "dtype": "categorical",
        "values": ["Single", "Married", "Widowed", "Separated", "Divorced"],
    },
    {
        "name": "NACIO",
        "description": "Nationality (NACIO): Citizenship or nationality status in Spain.",
        "dtype": "categorical",
        "values": ["Spanish", "Foreign", "Double nationality"],
    },
    {
        "name": "ESTUDIO",
        "description": "Education Level (ESTUDIO): Highest level of formal education completed.",
        "dtype": "ordinal",
        "values": [
            "Cannot read or write",
            "Incomplete primary",
            "Primary or equivalent",
            "Secondary 1st stage",
            "Secondary 2nd stage",
            "Intermediate professional education",
            "Higher professional education",
            "University studies",
        ],
    },
    {
        "name": "D_1",
        "description": "Self-Reported Health Status (D_1): General state of health reported for the individual.",
        "dtype": "ordinal",
        "values": ["Very good", "Good", "Fair", "Poor", "Very poor"],
    },
    {
        "name": "VISI_2_1",
        "description": "Vision Difficulty (VISI_2_1): Whether the person has significant difficulty reading standard newspaper print.",
        "dtype": "categorical",
        "values": ["Yes", "No"],
    },
    {
        "name": "MOVI_21_1",
        "description": "Indoor Mobility Difficulty (MOVI_21_1, target): Whether the person has significant difficulty walking or moving around inside the residential care center without aids or supervision.",
        "dtype": "categorical",
        "values": ["Yes", "No"],
    },
    {
        "name": "MOVI_22_1",
        "description": "Outdoor Mobility Difficulty (MOVI_22_1): Whether the person has significant difficulty walking or moving around outside the residential care center without aids or supervision.",
        "dtype": "categorical",
        "values": ["Yes", "No"],
    },
    {
        "name": "MOVI_25_1",
        "description": "Manual Dexterity Difficulty (MOVI_25_1): Whether the person has significant difficulty handling and moving objects using hands and arms without aids or supervision.",
        "dtype": "categorical",
        "values": ["Yes", "No"],
    },
]

# Deterministic 1-to-1 codebook mappings from integer survey codes ("1", "2", ...) to English labels
EDAD_CODEBOOK_MAPPINGS: dict[str, dict[str, str]] = {
    col["name"]: {str(idx): label for idx, label in enumerate(col["values"], start=1)}
    for col in EDAD_PUBLIC_SCHEMA_COLUMNS
}

# Dataset-level public schema headers
DATASET_SCHEMA_METADATA: dict[str, dict[str, Any]] = {
    "adult": {
        "dataset_name": "UCI Adult Income (Discretized)",
        "description": (
            "Public demographic and employment schema derived from US Census "
            "records for predicting annual income bracket."
        ),
        "target_column": "income",
        "columns": ADULT_PUBLIC_SCHEMA_COLUMNS,
    },
    "edad": {
        "dataset_name": "EDAD Spanish Disability Survey (INE 2020/2023)",
        "description": (
            "Spanish Survey of Disability, Personal Autonomy, and Dependency "
            "Situations (EDAD) conducted by INE for persons in residential centers, "
            "capturing demographics, health status, and functional limitations."
        ),
        "target_column": "MOVI_21_1",
        "columns": EDAD_PUBLIC_SCHEMA_COLUMNS,
    },
}
