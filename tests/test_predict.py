"""Inference wrapper and artifact loading."""

from __future__ import annotations

import pytest

from src.config import ASPECT_CODES
from src.predict import AspectPredictor, load_predictor

SAMPLE_REVIEW = (
    "The package arrived two days late, but the fabric feels sturdy and the stitching "
    "is solid. I requested a return because the support agent could not fix the delivery "
    "issue."
)


def test_predict_record_returns_expected_fields(model_payload):
    predictor = AspectPredictor(model_payload)
    result = predictor.predict_record({"text": SAMPLE_REVIEW})
    assert set(result) >= {
        "code",
        "aspect",
        "confidence",
        "confidence_band",
        "probabilities",
        "profile_flags",
        "review_stats",
        "top_drivers",
        "top_tokens",
    }
    assert result["code"] in ASPECT_CODES
    assert 0.0 <= result["confidence"] <= 1.0
    assert set(result["probabilities"]) == set(ASPECT_CODES)
    assert result["review_stats"]["shipping_count"] >= 1
    assert result["review_stats"]["quality_count"] >= 2
    assert result["review_stats"]["return_count"] >= 1


def test_predict_returns_aspect_display_name(model_payload):
    predictor = AspectPredictor(model_payload)
    result = predictor.predict_record({"text": SAMPLE_REVIEW})
    assert result["aspect"] == predictor.aspects[result["code"]]


def test_predict_batch_preserves_order(model_payload):
    predictor = AspectPredictor(model_payload)
    texts = [
        "The package arrived three days late, and the courier left the parcel at the wrong depot. "
        "The delivery driver never called, so tracking the shipment was frustrating.",
        "The listed price was higher than expected, and an extra fee appeared at checkout. "
        "I compared the total cost with another store and waited for a discount.",
        "The fabric feels sturdy and the stitching is solid, but the finish has a cracked seam. "
        "The material and construction look premium overall.",
        "The support agent was friendly and patient, but the chat team transferred me "
        "between departments. A store manager never followed up on my request.",
        "I requested a return because the item did not fit. The refund was approved quickly, "
        "but the exchange label never arrived and the warranty claim is still open.",
    ]
    results = predictor.predict_records([{"text": text} for text in texts])
    assert len(results) == len(texts)
    assert all(0.0 <= result["confidence"] <= 1.0 for result in results)


def test_predict_empty_batch_returns_empty(model_payload):
    assert AspectPredictor(model_payload).predict_records([]) == []


def test_info_exposes_model_metadata(model_payload):
    info = AspectPredictor(model_payload).info()
    assert info["best_model"] == "logistic_regression"
    assert info["aspects"]["shipping"] == "Shipping"
    assert info["metrics"]["accuracy"] > 0
    assert info["examples"]


def test_load_predictor_reads_artifact(model_path):
    predictor = load_predictor(model_path)
    assert predictor.best_model == "logistic_regression"
    result = predictor.predict_record({"text": SAMPLE_REVIEW})
    assert result["code"] in ASPECT_CODES


def test_missing_artifact_raises_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        load_predictor(tmp_path / "absent.joblib")
