# Model Card

## Model Details

- **Project:** `product-review-aspect-nlp-pipeline`
- **Task:** Five-aspect product-review classification
- **Labels:** `shipping` (Shipping), `pricing` (Pricing), `quality` (Quality), `service` (Customer Service), `returns` (Returns)
- **Selected model:** Logistic regression (`C=4.0`, `class_weight="balanced"`, `max_iter=2000`)
- **Features:** Word TF-IDF (1-2 grams, sublinear, max 6,000) plus seven numeric signals: word count, sentence count, shipping count, pricing count, quality count, service count and return count
- **Artifact:** `artifacts/model.joblib` with metadata in `artifacts/metadata.json`
- **License:** MIT

## Intended Use

This model is a synthetic benchmark and portfolio demonstration. It illustrates an end-to-end NLP workflow: deterministic data generation, validation, leakage-safe preprocessing, model comparison, holdout evaluation, explainability and API serving. It is intended for pipeline validation, reproducibility checks and teaching.

It is **not** intended for customer-satisfaction scoring, seller or product ranking, refund or warranty decisions, fraud screening, safety claims or any high-stakes assessment.

## Training Data

- 2,400 training reviews and 600 holdout reviews from `data/reviews.csv`.
- Reviews are generated from aspect-specific template banks (five subject phrases, six issue phrases, five descriptors, six sentence templates per aspect; 3-4 sentences per review; optional shared closing tails).
- 3% of rows receive a random label flip to another supported aspect.
- After noise, the training split contains Shipping 481, Pricing 481, Quality 478, Customer Service 479 and Returns 481 rows. The holdout split contains Shipping 121, Pricing 123, Quality 121, Customer Service 116 and Returns 119 rows.
- Mean review length in training is 50.1 words and 3.8 sentences.

## Evaluation

Model selection uses 3-fold stratified cross-validation on the training split with mean macro F1 as the primary metric.

| Candidate | CV Accuracy | CV Macro F1 | CV ROC AUC | CV Log loss |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.9679 | 0.9679 | 0.9785 | 0.2268 |
| Linear SVM (calibrated) | 0.9679 | 0.9679 | 0.9788 | 0.1993 |
| SGD log-loss | 0.9617 | 0.9616 | 0.9779 | 0.5879 |
| Multinomial NB (text only) | 0.9679 | 0.9679 | 0.9786 | 0.8124 |

Logistic regression was selected as the first registry entry among the three models tied at 0.9679 CV macro F1.

Holdout results (600 reviews, scored once):

| Metric | Value |
| --- | --- |
| Accuracy | 0.9717 |
| Balanced accuracy | 0.9717 |
| Macro F1 | 0.9716 |
| Weighted F1 | 0.9717 |
| ROC AUC (OVR) | 0.9818 |
| Log loss | 0.1925 |

| Aspect | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Shipping | 0.9750 | 0.9669 | 0.9710 | 121 |
| Pricing | 0.9917 | 0.9675 | 0.9794 | 123 |
| Quality | 0.9833 | 0.9752 | 0.9793 | 121 |
| Customer Service | 0.9417 | 0.9741 | 0.9576 | 116 |
| Returns | 0.9667 | 0.9748 | 0.9707 | 119 |

The most frequent holdout confusions were Quality predicted as Customer Service (3), Shipping predicted as Customer Service (2) and Pricing predicted as Returns (2).

## Explainability

Grouped permutation importance on the holdout split (macro F1, four repeats):

| Group | Share |
| --- | ---: |
| Aspect terms | 84.21% |
| Content | 13.08% |
| Length | 2.71% |

Top individual features: `service_count` (0.2415), `pricing_count` (0.1096), `text` (0.0647), `quality_count` (0.0326), `shipping_count` (0.0262), `word_count` (0.0097), `return_count` (0.0067) and `sentence_count` (0.0037).

Each prediction includes linear word cues (TF-IDF value times predicted-class coefficient) and rule-based profile flags. Cues are directional evidence, not causal explanations.

## Limitations

- Synthetic template reviews are repetitive and cleaner than real customer reviews containing sarcasm, mixed sentiment, typos, cross-product comparisons and multi-aspect complaints.
- The benchmark assumes one aspect label per review, while real reviews often discuss several aspects.
- Aspect terms are strongly separable by construction, so benchmark accuracy overstates real-world routing performance.
- Label noise is uniform and random; it does not model genuinely ambiguous, multi-aspect or sarcastic reviews.
- Keyword counters are transparent English heuristics and do not cover paraphrases, negation or non-English reviews.
- No sentiment, urgency, product category, defect severity or refund eligibility modeling.

## Ethical Considerations

Aspect classification can influence customer-service prioritization, seller ratings and consumer perception. This model was trained only on synthetic templates and has not been evaluated for fairness, calibration on real traffic or demographic bias. Any real-world use requires representative licensed data, human review, multi-aspect annotation policy, ongoing monitoring and privacy, consumer-protection and legal review.
