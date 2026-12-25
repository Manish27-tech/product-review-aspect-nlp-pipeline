"""Deterministic synthetic product-review corpus for five-aspect classification."""

from __future__ import annotations

import random

from .config import ASPECTS, TARGET, TEXT_COLUMN
from .text import compute_review_stats

BANKS = {
    "shipping": {
        "items": ["the package", "the parcel", "my order", "the box", "the shipment"],
        "issues": [
            "arrived a week late",
            "sat in the depot for three days",
            "was left outside in the rain",
            "showed up with crushed corners",
            "was missing a delivery scan",
            "went to the wrong address",
        ],
        "actors": ["the courier", "the delivery team", "the driver", "the warehouse staff"],
        "actions": [
            "track the parcel daily",
            "choose express shipping",
            "request a signature on delivery",
            "check the courier updates",
        ],
        "places": ["the regional depot", "the local sorting hub", "the final delivery station"],
        "sentences": [
            "The shipping experience started when {item} left {place}.",
            "Unfortunately, {item} {issue}, so I checked the tracking page again.",
            "{actor} explained the delivery delay, but {item} still {issue}.",
            "I had to {action} before {item} finally reached my street.",
            "The parcel arrived on schedule, and the delivery updates were clear from start to finish.",
            "Next time I will {action}, because {item} needs a dependable courier.",
        ],
    },
    "pricing": {
        "items": [
            "the listed price",
            "the sale price",
            "the total cost",
            "the discount",
            "the checkout total",
        ],
        "issues": [
            "was higher than the product page showed",
            "dropped right after I placed the order",
            "included an unexpected fee",
            "looked reasonable for the features",
            "matched the promotional offer",
            "seemed expensive for such a small item",
        ],
        "descriptors": [
            "reasonable",
            "higher than expected",
            "fair",
            "hard to justify",
            "competitive",
        ],
        "sentences": [
            "I compared the price of {item} against two other stores before ordering.",
            "At checkout, {item} {issue}, which changed how I felt about the purchase.",
            "The final cost was {descriptor}, and the discount code worked exactly as advertised.",
            "I recalculated my budget because {item} {issue}.",
            "For the value it offered, the price felt {descriptor} compared with similar products.",
            "Next time I will compare the total cost and wait for a better discount.",
        ],
    },
    "quality": {
        "items": ["the fabric", "the stitching", "the build", "the material", "the finish"],
        "issues": [
            "started fraying after two washes",
            "felt thin and flimsy",
            "held up beautifully after a month of use",
            "came with a cracked seam",
            "looked sturdy and well made",
            "lost its shape almost immediately",
        ],
        "descriptors": ["durable", "flimsy", "solid", "premium", "poorly finished"],
        "verdicts": ["excellent", "questionable", "solid", "inconsistent", "impressive"],
        "sentences": [
            "The quality of {item} stood out as soon as I unwrapped the product.",
            "After a week of use, {item} {issue}, which says a lot about the build.",
            "The material feels {descriptor}, and the overall finish matches the description.",
            "I inspected {item} closely and judged the workmanship to be {verdict}.",
            "Nothing about the construction felt poorly made, and the sturdy design held up well.",
            "I would buy this product again because the material and stitching feel {descriptor}.",
        ],
    },
    "service": {
        "items": [
            "the support agent",
            "the customer service team",
            "the chat representative",
            "the hotline staff",
            "the store manager",
        ],
        "issues": [
            "answered within two minutes",
            "sounded bored and unhelpful",
            "walked me through the fix patiently",
            "kept transferring me between departments",
            "ignored my messages for three days",
            "resolved the issue on the first call",
        ],
        "descriptors": ["helpful", "rude", "patient", "unresponsive", "professional"],
        "sentences": [
            "I contacted customer service because I needed help with my account.",
            "{item} {issue}.",
            "The support experience felt {descriptor}, and I appreciated the clear communication.",
            "I waited on the hotline while the representative checked my request.",
            "A friendly agent followed up the next day to confirm everything was working.",
            "Good customer service makes a big difference, and this team was {descriptor}.",
        ],
    },
    "returns": {
        "items": [
            "the return process",
            "the refund",
            "the exchange",
            "the replacement",
            "the warranty claim",
        ],
        "issues": [
            "was approved within an hour",
            "took three weeks to process",
            "required four photos and a receipt",
            "was completed faster than expected",
            "was denied without a clear reason",
            "went through smoothly at the drop-off point",
        ],
        "descriptors": ["simple", "frustrating", "straightforward", "slow", "hassle-free"],
        "sentences": [
            "I requested a return because the item did not fit my needs.",
            "{item} {issue}, so I kept a copy of the confirmation.",
            "The refund policy was {descriptor}, and the exchange label was easy to print.",
            "I took the item to the return counter and waited for the refund to clear.",
            "The replacement was approved after the return was processed, and the exchange felt {descriptor}.",
            "I would use this return policy again because {item} {issue}.",
        ],
    },
}

TAILS = [
    "Overall, I would share this experience with friends.",
    "That was the main takeaway from my purchase.",
    "I hope the company keeps this up.",
]
NOISE_RATE = 0.03


def _snippet(rng: random.Random, aspect: str) -> str:
    bank = BANKS[aspect]
    sentences = rng.sample(bank["sentences"], rng.randint(3, 4))
    values = {
        "item": rng.choice(bank["items"]),
        "issue": rng.choice(bank["issues"]),
        "actor": rng.choice(bank["actors"]) if "actors" in bank else "",
        "action": rng.choice(bank["actions"]) if "actions" in bank else "",
        "place": rng.choice(bank["places"]) if "places" in bank else "",
        "descriptor": rng.choice(bank["descriptors"]) if "descriptors" in bank else "",
        "verdict": rng.choice(bank["verdicts"]) if "verdicts" in bank else "",
    }
    lines = [sentence.format(**values) for sentence in sentences]
    if rng.random() < 0.3:
        lines.append(rng.choice(TAILS))
    return " ".join(lines)


def _row(rng: random.Random, aspect: str, index: int) -> dict:
    text = _snippet(rng, aspect)
    label = aspect
    if rng.random() < NOISE_RATE:
        label = rng.choice([candidate for candidate in ASPECTS if candidate != aspect])
    row = {"review_id": f"V{index:05d}", TEXT_COLUMN: text}
    row.update(compute_review_stats(text))
    row[TARGET] = label
    return row


def build_dataset(
    train_per_aspect: int = 480,
    test_per_aspect: int = 120,
    seed: int = 42,
) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    for aspect in ASPECTS:
        for _ in range(train_per_aspect):
            row = _row(rng, aspect, len(rows))
            row["split"] = "train"
            rows.append(row)
        for _ in range(test_per_aspect):
            row = _row(rng, aspect, len(rows))
            row["split"] = "test"
            rows.append(row)
    rng.shuffle(rows)
    for index, row in enumerate(rows):
        row["review_id"] = f"V{index:05d}"
    return rows


def label_counts(rows: list[dict], split: str | None = None) -> dict[str, int]:
    selected = [row for row in rows if split is None or row["split"] == split]
    return {
        ASPECTS[code]: sum(row[TARGET] == code for row in selected)
        for code in ASPECTS
    }
