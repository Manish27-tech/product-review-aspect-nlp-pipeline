# Data Card

## Dataset Summary

- **File:** `data/reviews.csv` (committed, deterministic)
- **Rows:** 3,000 synthetic product reviews
- **Splits:** 2,400 train / 600 test
- **Task:** Five-aspect review classification
- **Labels:** `shipping`, `pricing`, `quality`, `service`, `returns`
- **Generation script:** `scripts/build_dataset.py` (seed `42`)

## Collection and Generation

The corpus is fully synthetic and offline. For each aspect, `src/generator.py` creates 480 training rows and 120 test rows before label noise. Each row samples 3-4 sentences from a six-template bank for the aspect, fills placeholders from subject, issue, descriptor and (for shipping) actor/action/place banks, and appends a shared closing tail with 30% probability.

Before shuffling, 3% of rows are assigned a random different aspect label to simulate label noise. Rows are shuffled with a fixed seed and assigned stable IDs `V00000` through `V02999`.

## Label Distribution

| Aspect code | Display name | Generated train | Train after noise | Generated test | Test after noise |
| --- | --- | ---: | ---: | ---: | ---: |
| `shipping` | Shipping | 480 | 481 | 120 | 121 |
| `pricing` | Pricing | 480 | 481 | 120 | 123 |
| `quality` | Quality | 480 | 478 | 120 | 121 |
| `service` | Customer Service | 480 | 479 | 120 | 116 |
| `returns` | Returns | 480 | 481 | 120 | 119 |
| **Total** | | **2,400** | **2,400** | **600** | **600** |

## Schema

| Column | Type | Description |
| --- | --- | --- |
| `review_id` | string | Stable row identifier (`V00000` style) |
| `text` | string | Synthetic review text (3-4 sentences plus optional tail) |
| `word_count` | integer | Word-token count from `src/text.py` |
| `sentence_count` | integer | Sentence count split on `.`, `!`, `?` |
| `shipping_count` | integer | Shipping/delivery keyword matches |
| `pricing_count` | integer | Price/cost/discount keyword matches |
| `quality_count` | integer | Quality/material/durability keyword matches |
| `service_count` | integer | Customer-service/support keyword matches |
| `return_count` | integer | Return/refund/exchange/warranty matches |
| `aspect` | string | Target aspect code |
| `split` | string | `train` or `test` |

## Preprocessing

- Text: lowercase word TF-IDF with unigrams and bigrams, unicode accent stripping, sublinear TF, at most 6,000 features. Fitted inside each CV fold.
- Numeric signals: median imputation and standard scaling inside the pipeline. Fitted inside each CV fold.
- No external corpus, pretrained embeddings or network access is required.

## Quality Checks

`src/data.py` enforces:

- required columns are present;
- `split` contains only `train` and `test`;
- `aspect` contains only supported codes;
- no missing feature values;
- no empty review text;
- both splits are non-empty;
- every aspect appears in each split.

`scripts/check_ready.py` additionally verifies the committed split sizes (2,400 / 600), aspect count, preprocessed matrix shape and model artifact loadability.

## Descriptive Statistics

- Mean training review length: 50.1 words, 3.8 sentences.
- Training rows containing at least one cue from each family: Shipping 20.0%, Pricing 20.0%, Quality 32.0%, Customer Service 26.0%, Returns 20.0%.
- Aspect cue families are mostly disjoint by construction, with some cross-family overlap from shared vocabulary such as "delivery" and "return".

## Intended Use and Limitations

This dataset exists to validate pipeline mechanics, leakage control, reproducibility and API behavior. It is not a sample of real customer reviews. Template repetition, deliberate aspect separability, uniform random label noise and English-only keyword heuristics all limit real-world validity. Do not use it to make claims about actual customer opinion, seller performance, product safety or refund eligibility, or as a substitute for licensed, consented, representative review data.
