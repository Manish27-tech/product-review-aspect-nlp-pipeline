"""Configuration invariants."""

from __future__ import annotations

from src.config import (
    ASPECT_CODES,
    ASPECTS,
    FEATURE_GROUPS,
    FEATURE_NAMES,
    STAT_FEATURES,
    TARGET,
    TEXT_COLUMN,
)


def test_feature_names_are_unique():
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))


def test_target_and_text_columns():
    assert TARGET == "aspect"
    assert TEXT_COLUMN == "text"
    assert TEXT_COLUMN in FEATURE_NAMES
    assert TARGET not in FEATURE_NAMES


def test_feature_groups_cover_every_input():
    grouped = [name for names in FEATURE_GROUPS.values() for name in names]
    assert set(grouped) == set(FEATURE_NAMES)
    assert len(grouped) == len(set(grouped))
    assert set(FEATURE_GROUPS) == {"content", "length", "aspect_terms"}


def test_aspect_registry_is_complete():
    assert len(ASPECT_CODES) == 5
    assert set(ASPECTS) == set(ASPECT_CODES)
    assert ASPECTS["shipping"] == "Shipping"
    assert ASPECTS["service"] == "Customer Service"


def test_stat_features_are_numeric_side_features():
    assert len(STAT_FEATURES) == 7
    assert set(STAT_FEATURES).isdisjoint({TEXT_COLUMN, TARGET})
