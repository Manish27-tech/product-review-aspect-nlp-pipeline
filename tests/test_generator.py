"""Synthetic aspect generator behaviour."""

from __future__ import annotations

from src.config import ASPECTS, FEATURE_NAMES, TARGET
from src.generator import build_dataset, label_counts


def test_build_dataset_returns_requested_rows():
    rows = build_dataset(train_per_aspect=20, test_per_aspect=5, seed=3)
    assert len(rows) == 125
    assert sum(row["split"] == "train" for row in rows) == 100
    assert sum(row["split"] == "test" for row in rows) == 25


def test_build_dataset_is_deterministic():
    first = build_dataset(train_per_aspect=15, test_per_aspect=5, seed=11)
    second = build_dataset(train_per_aspect=15, test_per_aspect=5, seed=11)
    assert first == second


def test_different_seeds_produce_different_rows():
    first = build_dataset(train_per_aspect=10, test_per_aspect=4, seed=1)
    second = build_dataset(train_per_aspect=10, test_per_aspect=4, seed=2)
    assert first != second


def test_every_review_has_the_full_schema():
    rows = build_dataset(train_per_aspect=8, test_per_aspect=3, seed=5)
    expected = set(FEATURE_NAMES + [TARGET, "split", "review_id"])
    for row in rows:
        assert set(row) == expected
        assert row[TARGET] in ASPECTS
        assert row["text"].strip()
        assert row["word_count"] >= 12
        assert row["sentence_count"] >= 2
        assert row["shipping_count"] >= 0
        assert row["pricing_count"] >= 0
        assert row["quality_count"] >= 0
        assert row["service_count"] >= 0
        assert row["return_count"] >= 0


def test_review_ids_are_unique_after_shuffle():
    rows = build_dataset(train_per_aspect=10, test_per_aspect=4, seed=9)
    ids = [row["review_id"] for row in rows]
    assert len(ids) == len(set(ids))
    assert ids == [f"V{index:05d}" for index in range(len(rows))]


def test_label_counts_cover_every_aspect():
    rows = build_dataset(train_per_aspect=40, test_per_aspect=10, seed=9)
    train_counts = label_counts(rows, "train")
    test_counts = label_counts(rows, "test")
    assert set(train_counts) == set(ASPECTS.values())
    assert sum(train_counts.values()) == 200
    assert sum(test_counts.values()) == 50
    assert sum(label_counts(rows).values()) == 250
