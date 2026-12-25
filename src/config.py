"""Project paths and product-review aspect classification settings."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"
DATA_DIR = ROOT_DIR / "data"
WEB_DIR = ROOT_DIR / "web"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
DATASET_PATH = DATA_DIR / "reviews.csv"

RANDOM_STATE = 42
DEFAULT_CV_FOLDS = 3

TARGET = "aspect"
TEXT_COLUMN = "text"
ASPECTS = {
    "shipping": "Shipping",
    "pricing": "Pricing",
    "quality": "Quality",
    "service": "Customer Service",
    "returns": "Returns",
}
ASPECT_CODES = list(ASPECTS)

STAT_FEATURES = [
    "word_count",
    "sentence_count",
    "shipping_count",
    "pricing_count",
    "quality_count",
    "service_count",
    "return_count",
]
FEATURE_NAMES = [TEXT_COLUMN] + STAT_FEATURES
FEATURE_GROUPS = {
    "content": [TEXT_COLUMN],
    "length": ["word_count", "sentence_count"],
    "aspect_terms": [
        "shipping_count",
        "pricing_count",
        "quality_count",
        "service_count",
        "return_count",
    ],
}

CONFIDENCE_BANDS = (
    (0.50, "low"),
    (0.70, "moderate"),
    (0.90, "high"),
    (1.01, "very high"),
)
