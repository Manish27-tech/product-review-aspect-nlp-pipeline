# API Guide

Start the service from the repository root after installing dependencies:

```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

The committed `artifacts/model.joblib` is loaded at startup. Interactive OpenAPI docs are available at <http://127.0.0.1:8000/docs>.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness check and selected model name |
| `GET` | `/api/aspects` | Supported aspect codes mapped to display names |
| `GET` | `/api/examples` | One reference holdout review per aspect |
| `GET` | `/api/model` | Model metadata, metrics, group and feature importances, examples |
| `POST` | `/api/predict` | Classify one review |
| `POST` | `/api/predict/batch` | Classify 1-16 reviews |
| `GET` | `/` | Review / Lens browser interface |

## Classify One Review

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"The package arrived three days late and the courier left the parcel at the wrong depot."}'
```

Request schema:

```json
{"text": "string, 1 to 12000 characters"}
```

Response schema:

```json
{
  "code": "shipping",
  "aspect": "Shipping",
  "confidence": 0.94,
  "confidence_band": "very high",
  "probabilities": {"shipping": 0.94, "pricing": 0.01, "quality": 0.02, "service": 0.02, "returns": 0.01},
  "profile_flags": ["shipping cues present"],
  "review_stats": {
    "word_count": 14,
    "sentence_count": 1,
    "shipping_count": 5,
    "pricing_count": 0,
    "quality_count": 0,
    "service_count": 0,
    "return_count": 0
  },
  "top_drivers": [
    {"feature": "service_count", "group": "aspect_terms", "importance": 0.2415}
  ],
  "top_tokens": [
    {"token": "parcel", "weight": 1.2345, "direction": "supports"}
  ]
}
```

Field notes:

- `code` is one of `shipping`, `pricing`, `quality`, `service`, `returns`.
- `aspect` is the human-readable display name; `service` maps to `Customer Service`.
- `confidence` is the maximum class probability; `confidence_band` maps it to `low` (< 0.50), `moderate` (< 0.70), `high` (< 0.90) or `very high`.
- `profile_flags` lists detected cue families, `multiple aspect cues present` when two or more families appear, and `short review` (< 25 words) or `long review` (> 75 words).
- `top_drivers` echoes the five highest holdout permutation importances from the training artifact.
- `top_tokens` lists TF-IDF tokens ranked by absolute linear contribution to the predicted class.

## Batch Classification

```bash
curl -X POST http://127.0.0.1:8000/api/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"texts":[{"text":"The package arrived late and the courier left the box at the depot."},{"text":"The refund was approved quickly after I requested a return."}]}'
```

The request accepts 1-16 objects with a `text` field. Predictions are returned in the same order as `predictions`.

## Other Endpoints

```bash
curl http://127.0.0.1:8000/api/health
curl http://127.0.0.1:8000/api/aspects
curl http://127.0.0.1:8000/api/examples
curl http://127.0.0.1:8000/api/model
```

## Validation and Errors

| Condition | Status |
| --- | --- |
| Empty or missing `text` | 422 |
| Text longer than 12,000 characters | 422 |
| Empty `texts` list or more than 16 items | 422 |
| Model artifact missing at startup | `/api/health` returns 503 with training hint |

## Browser UI

Open <http://127.0.0.1:8000>. Review / Lens loads model metrics and reference reviews from the API, classifies text on submit, and renders aspect probabilities, confidence band, review statistics, flags and word evidence.
