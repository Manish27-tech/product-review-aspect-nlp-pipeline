"""Review statistics, aspect flags and confidence bands."""

from __future__ import annotations

from src.config import CONFIDENCE_BANDS
from src.text import compute_review_stats, confidence_band, profile_flags


def test_stats_count_shipping_and_delivery_cues():
    stats = compute_review_stats(
        "The package arrived three days late, and the courier left the parcel "
        "at the wrong depot. The shipping updates were unclear, and the delivery "
        "driver never called."
    )
    assert stats["word_count"] >= 20
    assert stats["sentence_count"] == 2
    assert stats["shipping_count"] == 8


def test_stats_count_pricing_quality_service_and_return_cues():
    stats = compute_review_stats(
        "The listed price and extra fee at checkout made the total cost hard to justify. "
        "The fabric feels sturdy and the stitching is solid, though the finish looks cheap. "
        "The support agent was friendly and patient, but the chat team transferred me "
        "between departments. I requested a return and the refund was approved before "
        "the exchange label arrived."
    )
    assert stats["sentence_count"] == 4
    assert stats["pricing_count"] >= 5
    assert stats["quality_count"] >= 5
    assert stats["service_count"] >= 7
    assert stats["return_count"] >= 3


def test_stats_are_non_negative_for_plain_text():
    stats = compute_review_stats("The cat sat on the mat.")
    assert all(value >= 0 for value in stats.values())
    assert stats["word_count"] == 6
    assert stats["shipping_count"] == 0
    assert stats["pricing_count"] == 0
    assert stats["quality_count"] == 0
    assert stats["service_count"] == 0
    assert stats["return_count"] == 0


def test_profile_flags_describe_review_signals():
    flags = profile_flags(
        "The package arrived late and the box was crushed, so I requested a return "
        "and the refund was approved quickly. The material feels sturdy and the "
        "stitching is solid overall, but the quality still disappointed me."
    )
    assert "shipping cues present" in flags
    assert "return cues present" in flags
    assert "quality cues present" in flags
    assert "multiple aspect cues present" in flags
    assert "pricing cues present" not in flags
    assert "short review" not in flags


def test_profile_flags_warn_about_short_review():
    assert "short review" in profile_flags("The cat sat on the mat.")


def test_confidence_bands_map_boundaries():
    assert confidence_band(0.49, CONFIDENCE_BANDS) == "low"
    assert confidence_band(0.50, CONFIDENCE_BANDS) == "moderate"
    assert confidence_band(0.70, CONFIDENCE_BANDS) == "high"
    assert confidence_band(0.90, CONFIDENCE_BANDS) == "very high"
