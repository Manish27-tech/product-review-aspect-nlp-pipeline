"""Review statistics and aspect keyword signals shared by data and inference."""

from __future__ import annotations

import re

WORD_RE = re.compile(r"[A-Za-z0-9$%.,'!?-]+")
SENTENCE_RE = re.compile(r"[.!?]+")
SHIPPING_RE = re.compile(
    r"\b(?:shipping|shipment|delivery|deliveries|courier|parcel|package|box|"
    r"tracking|arriv(?:e|es|ed)|depot|driver|warehouse)\b",
    re.IGNORECASE,
)
PRICING_RE = re.compile(
    r"\b(?:price|prices|priced|pricing|cost|costs|total|discount|discounts|value|"
    r"fee|fees|sale|checkout|budget|expensive|overpriced|affordable|cheap|cheaper|"
    r"deal|deals|worth)\b",
    re.IGNORECASE,
)
QUALITY_RE = re.compile(
    r"\b(?:quality|material|materials|fabric|stitching|seams?|build|finish|"
    r"construction|workmanship|sturdy|flimsy|durab\w*|solid|premium|defect\w*|"
    r"cracked|design)\b",
    re.IGNORECASE,
)
SERVICE_RE = re.compile(
    r"\b(?:service|support|staff|representatives?|agents?|helpful|rude|patient|"
    r"unresponsive|professional|friendly|hotline|chat|team|manager|departments?|"
    r"communication)\b",
    re.IGNORECASE,
)
RETURN_RE = re.compile(
    r"\b(?:returns?|returned|returning|refunds?|refunded|exchanges?|exchanged|"
    r"replacement|warranty|rma)\b",
    re.IGNORECASE,
)

CUE_FIELDS = (
    ("shipping_count", "shipping cues present"),
    ("pricing_count", "pricing cues present"),
    ("quality_count", "quality cues present"),
    ("service_count", "service cues present"),
    ("return_count", "return cues present"),
)


def compute_review_stats(text: str) -> dict:
    return {
        "word_count": len(WORD_RE.findall(text)),
        "sentence_count": len([part for part in SENTENCE_RE.split(text) if part.strip()]),
        "shipping_count": len(SHIPPING_RE.findall(text)),
        "pricing_count": len(PRICING_RE.findall(text)),
        "quality_count": len(QUALITY_RE.findall(text)),
        "service_count": len(SERVICE_RE.findall(text)),
        "return_count": len(RETURN_RE.findall(text)),
    }


def profile_flags(text: str) -> list[str]:
    stats = compute_review_stats(text)
    flags = [label for field, label in CUE_FIELDS if stats[field] > 0]
    if sum(stats[field] > 0 for field, _ in CUE_FIELDS) >= 2:
        flags.append("multiple aspect cues present")
    if stats["word_count"] < 25:
        flags.append("short review")
    if stats["word_count"] > 75:
        flags.append("long review")
    return flags


def confidence_band(confidence: float, bands) -> str:
    for threshold, label in bands:
        if confidence < threshold:
            return label
    return bands[-1][1]
