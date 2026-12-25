# Architecture

## Overview

`product-review-aspect-nlp-pipeline` routes a short product review to one of five aspects: Shipping, Pricing, Quality, Customer Service or Returns. The repository is split into a deterministic synthetic data source, a scikit-learn training and evaluation stack, an explanation layer, and a FastAPI serving layer with a static browser UI.

## Data Flow

1. `src/generator.py` produces balanced aspect-tagged review rows with fixed templates, injected keyword signals and 3% label noise.
2. `scripts/build_dataset.py` writes `data/reviews.csv`.
3. `src/data.py` validates the CSV schema, split values, aspect codes, non-empty text and non-null features.
4. `src/features.py` builds a `ColumnTransformer` with word TF-IDF over `text` and imputed, standardized numeric signals.
5. `src/models.py` defines four candidate pipelines and runs stratified cross-validation on the training split only.
6. `src/train.py` selects the best mean macro F1, refits on all training rows, evaluates the holdout once, computes permutation importance and writes artifacts and reports.
7. `src/api.py` serves predictions, examples and metadata; `web/` renders the Review / Lens interface.

## Modules

| Module | Responsibility |
| --- | --- |
| `src/config.py` | Paths, aspect registry, feature names, feature groups, confidence bands |
| `src/text.py` | Word/sentence counts, aspect keyword regexes, review flags, confidence bands |
| `src/generator.py` | Deterministic synthetic five-aspect review corpus |
| `src/data.py` | CSV loading, validation, feature/target split, dataset summary |
| `src/features.py` | Word TF-IDF plus numeric preprocessing pipelines |
| `src/models.py` | Classifier registry and cross-validation selection |
| `src/evaluate.py` | Holdout metrics, confusion matrix, per-class and CV figures |
| `src/explain.py` | Grouped permutation importance, CSV export, linear word cues |
| `src/train.py` | Training orchestration, artifact and report export |
| `src/predict.py` | `AspectPredictor` inference wrapper and artifact loading |
| `src/schemas.py` | Pydantic request and response contracts |
| `src/api.py` | FastAPI endpoints and static UI mounting |
| `src/__main__.py` | `info`, `predict`, `serve` CLI commands |

## Features

- **Text block (`content`):** word TF-IDF with unigrams and bigrams, lowercase, unicode accent stripping, sublinear TF and at most 6,000 features.
- **Length block (`length`):** `word_count`, `sentence_count`.
- **Aspect-term block (`aspect_terms`):** `shipping_count`, `pricing_count`, `quality_count`, `service_count`, `return_count`.
- Numeric blocks are median-imputed and standard-scaled inside the pipeline.
- `MultinomialNB` uses a text-only variant because multinomial counts cannot consume negative scaled numeric features.

## Model Selection and Evaluation

- Four registry entries: logistic regression, calibrated linear SVM, SGD log-loss and multinomial Naive Bayes.
- 3-fold `StratifiedKFold` on the 2,400-row training split.
- Primary selection metric: mean macro F1. Ties resolve by registry order.
- Holdout split (600 rows) is scored once with the selected estimator.
- Reported holdout metrics: accuracy, balanced accuracy, macro F1, weighted F1, ROC AUC OVR, log loss, per-class table and 5x5 confusion matrix.

## Explainability

- Permutation importance with macro F1 scoring on the holdout split, aggregated into `content`, `length` and `aspect_terms` groups.
- Per-feature importance exported to `reports/feature_importance.csv` and JSON.
- Per-prediction word cues derived from TF-IDF values multiplied by the predicted class's linear coefficients, labelled `supports` or `opposes`.
- Profile flags mark which aspect cue families are present, multiple-cue reviews and short/long reviews.

## Serving

- `create_app(model_path)` loads a joblib payload and exposes JSON endpoints under `/api`.
- `/api/predict` and `/api/predict/batch` validate payloads with Pydantic.
- `web/index.html`, `web/styles.css` and `web/app.js` provide a static client with no build step.
- If the artifact is absent at import time, the app starts in an untrained state and `/api/health` returns HTTP 503 with the training hint.

## Reproducibility

- Fixed seed (`42`), fixed split and fixed random states for CV, estimators and permutation importance.
- All preprocessing is fitted inside each CV fold.
- CI rebuilds the dataset, lints, runs tests, retrains and verifies readiness on Python 3.11.
