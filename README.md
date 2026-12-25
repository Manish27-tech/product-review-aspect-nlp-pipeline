# Product Review Aspect NLP Pipeline

An end-to-end, CPU-friendly NLP pipeline that routes short product reviews to **five aspects**: Shipping, Pricing, Quality, Customer Service and Returns. It combines word TF-IDF with review-length and aspect-cue signals (word count, sentence count, shipping, pricing, quality, service and return keyword counts), compares four classifiers under stratified cross-validation, evaluates once on a holdout split, explains predictions with permutation importance and word-level evidence, and ships with a FastAPI service, browser UI, tests, CI and documentation.

This is a new portfolio project distinct from my earlier NLP work on news topics, movie sentiment, support intents, phishing email, toxic comments, language identification, resume role classification, medical specialty routing, legal contract clause classification, document type classification, support-ticket priority triage, job-posting seniority classification, emotion classification, readability-level classification and recipe cuisine classification. Here the task is **five-aspect product-review classification** from review text plus length and aspect-term signals.

> **Synthetic benchmark.** Reviews are generated from aspect-specific templates with controlled label noise. Metrics validate pipeline mechanics, leakage control and reproducibility. They do not measure real-world review understanding and must not be used for customer-satisfaction, safety or business decisions.

## Highlights

- Five-aspect review classification: `shipping`, `pricing`, `quality`, `service`, `returns`
- Word TF-IDF (1-2 grams, sublinear) plus seven signals: word count, sentence count, shipping count, pricing count, quality count, service count and return count
- Logistic regression, calibrated linear SVM, SGD log-loss and multinomial Naive Bayes
- 3-fold stratified CV scored on accuracy, balanced accuracy, macro/weighted F1, ROC AUC OVR and log loss
- Holdout evaluation with a 5x5 confusion matrix and per-aspect quality chart
- Permutation importance by input and by group (`content`, `length`, `aspect_terms`)
- Per-prediction word cues with supports/opposes direction, review flags and confidence bands
- FastAPI JSON API, batch endpoint and dependency-free browser UI ("Review / Lens")
- Deterministic dataset builder, committed model artifact, 65 pytest tests and GitHub Actions CI
- MIT licensed

## Results (synthetic holdout, 600 reviews)

Model selection uses mean cross-validated macro F1. Logistic regression, calibrated linear SVM and multinomial Naive Bayes tied at 0.9679 CV macro F1; `logistic_regression` was selected as the first entry in the registry and offers strong calibration and direct word-level interpretability.

| Metric | Value |
| --- | --- |
| Accuracy | 0.9717 |
| Balanced accuracy | 0.9717 |
| Macro F1 | 0.9716 |
| Weighted F1 | 0.9717 |
| ROC AUC (OVR) | 0.9818 |
| Log loss | 0.1925 |

Cross-validation (3 folds, mean scores):

| Model | Accuracy | Macro F1 | ROC AUC | Log loss |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.9679 | 0.9679 | 0.9785 | 0.2268 |
| Linear SVM (calibrated) | 0.9679 | 0.9679 | 0.9788 | 0.1993 |
| SGD log-loss | 0.9617 | 0.9616 | 0.9779 | 0.5879 |
| Multinomial NB (text only) | 0.9679 | 0.9679 | 0.9786 | 0.8124 |

Per-aspect holdout results:

| Aspect | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Shipping | 0.9750 | 0.9669 | 0.9710 | 121 |
| Pricing | 0.9917 | 0.9675 | 0.9794 | 123 |
| Quality | 0.9833 | 0.9752 | 0.9793 | 121 |
| Customer Service | 0.9417 | 0.9741 | 0.9576 | 116 |
| Returns | 0.9667 | 0.9748 | 0.9707 | 119 |

Grouped permutation importance on the holdout split was **84.21% aspect terms**, **13.08% content** and **2.71% length**. For this synthetic benchmark, the explicit cue counters carry most of the incremental signal even alongside a 6,000-feature word TF-IDF block; the TF-IDF content block remains a meaningful second contributor and all groups are computed, validated and exposed in the API.

## Dataset

Rebuild the committed CSV deterministically:

```bash
python scripts/build_dataset.py
```

- 3,000 reviews: 2,400 train / 600 test
- 480 train + 120 test reviews generated per aspect before label noise
- Aspect-specific banks of 5 subject phrases, 6 issue phrases, 5 descriptors, 6 sentence templates and optional shared tails
- 3-4 sentences per review sampled from a 6-sentence template bank, with optional shared closing tails
- 3% random label flips to another supported aspect
- Final shuffle with stable `V00000`-style review IDs

Columns: `review_id`, `text`, `word_count`, `sentence_count`, `shipping_count`, `pricing_count`, `quality_count`, `service_count`, `return_count`, `aspect`, `split`.

Only the training split is used for cross-validation and model selection. The holdout split is scored once with the selected estimator.

## Pipeline

1. **Generate** a balanced, deterministic review stream (`src/generator.py`).
2. **Validate** schema, supported aspect codes, split integrity, aspect coverage, feature completeness and non-empty text (`src/data.py`).
3. **Preprocess** text with word TF-IDF and median-impute, standardize numeric length and aspect-term signals (`src/features.py`).
4. **Compare** four classifiers with 3-fold stratified CV (`src/models.py`).
5. **Select** the best mean macro F1 and refit on the full training split.
6. **Evaluate** once on holdout; export metrics, confusion matrix, per-class chart, CV comparison and corpus chart (`src/evaluate.py`).
7. **Explain** with permutation importance and linear word-level cues (`src/explain.py`).
8. **Serve** the artifact with FastAPI and the browser UI (`src/api.py`, `web/`).

## Quickstart

```bash
python -m pip install -r requirements.txt
python scripts/build_dataset.py
python -m src.train --cv-folds 3
python -m pytest
python -m ruff check src tests scripts
```

Serve the app:

```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. The committed `artifacts/model.joblib` and `artifacts/metadata.json` let the API start without retraining.

CLI examples:

```bash
python scripts/predict_example.py
python scripts/predict_example.py --file examples/pricing_example.json
python -m src predict --text "The package arrived three days late and the courier left the parcel at the wrong depot."
python -m src info
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness and model name |
| `GET` | `/api/aspects` | Supported aspect codes and names |
| `GET` | `/api/examples` | One reference holdout review per aspect |
| `GET` | `/api/model` | Metadata, metrics, importances and examples |
| `POST` | `/api/predict` | Classify one review |
| `POST` | `/api/predict/batch` | Classify 1-16 reviews |
| `GET` | `/` | Browser interface |

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"The package arrived three days late and the courier left the parcel at the wrong depot."}'
```

The live model returns the full probability distribution, flags, statistics, drivers and word cues.

## Project Structure

```text
.github/workflows/ci.yml    # lint, dataset rebuild, tests, train, readiness
artifacts/                  # committed model.joblib + metadata.json
data/reviews.csv            # committed synthetic dataset
docs/                       # architecture, model card, data card, API guide
examples/                   # shipping, pricing and quality review payloads
reports/                    # metrics, JSON summaries and generated figures
scripts/                    # dataset build, readiness, example scoring
src/                        # config, generator, features, models, train, API
tests/                      # 65-test pytest suite
web/                        # browser interface
Dockerfile
Makefile
pyproject.toml
requirements.txt
```

## Docker

```bash
docker build -t review-lens .
docker run --rm -p 8000:8000 review-lens
```

The image rebuilds the dataset, trains the reference pipeline and serves the API with a health check.

## Engineering Notes

- **Determinism:** fixed seed, fixed split, fixed random states for CV, estimators and permutation importance.
- **Leakage control:** TF-IDF, imputer and scaler live inside the scikit-learn pipeline and are fitted inside each CV fold.
- **Model selection:** cross-validated macro F1; ROC AUC and log loss are reported as secondary checks. Holdout is untouched until final evaluation.
- **Serialization:** one joblib payload stores the model, aspect registry, metrics, importances, confidence bands and UI examples.
- **Tests:** 65 tests cover configuration, generator determinism, validation, features, model registry, metrics, explanations, inference, API contracts and training orchestration.
- **Lint and CI:** ruff (`E`, `F`, `I`, `B`) and GitHub Actions on Python 3.11.
- **Offline:** no network or external corpus is required.

## Limitations

- Template-generated reviews are repetitive and cleaner than real reviews with sarcasm, mixed sentiment, typos, comparisons across products and nested clauses.
- Real reviews often mention several aspects at once; the benchmark assigns exactly one noisy aspect label per review.
- Aspect vocabulary is deliberately separable, so results overstate accuracy compared with real-world review routing.
- Random uniform label noise does not represent multi-aspect, ambiguous or sarcastic reviews.
- Shipping, pricing, quality, service and return counters are transparent English keyword heuristics, not exhaustive taxonomies.
- Five coarse aspect labels only; no sentiment, urgency, product category, defect severity or refund eligibility analysis.
- **Not for customer-satisfaction scoring, fraud or warranty decisions, seller ranking, safety claims or any high-stakes assessment.**

## Ethical Use

Aspect labels can affect seller ratings, customer-service staffing, refund handling and consumer trust. This project is a synthetic benchmark and portfolio demonstration only. It has not been validated for production use, fairness, demographic bias or commercial review data. Any real-world deployment would require human oversight, representative licensed review corpora across languages and product categories, annotation guidelines for multi-aspect reviews, calibration monitoring and privacy, consumer-protection and legal review.

## License

MIT. See [LICENSE](LICENSE).
