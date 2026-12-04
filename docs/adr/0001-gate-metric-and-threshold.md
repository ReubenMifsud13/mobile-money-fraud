# ADR 0001: Gate metric and threshold

Status: accepted
Date: 2026-12-04
Owner: model owner (Reuben Mifsud). Any change to the metric or threshold needs a new ADR that supersedes this one, written before the model is judged against it.

## Context

The quality gate blocks a release when the model scores below a threshold on a frozen holdout (steps 577-718, 67,657 scored rows, 1,544 frauds). Fraud is rare: 2.1% of scored rows in validation and 2.3% in the holdout.

| Measure | Validation (409-576) | Frozen holdout (577-718) |
|---|---|---|
| AUPRC | 0.8973 (95% interval 0.8867 to 0.9066) | 0.9139 (0.9039 to 0.9228) |
| ROC-AUC | 0.9968 | 0.9971 |
| Precision at review budget | 0.9079 (1,400 reviews) | 0.9358 (1,183 reviews) |
| Recall at review budget | 0.7124 | 0.7170 |
| Random ranking (fraud rate) | 0.0206 | 0.0228 |
| Always predict legitimate (accuracy) | 0.9794 | 0.9772 |
| Legacy rule, amount >= 200,000 (precision / recall) | 0.0332 / 0.6867 | 0.0372 / 0.6839 |

## Decision

Gate on AUPRC (average precision) with a threshold of 0.85.

The threshold was derived from the validation window only: the lower end of its bootstrap interval (0.887), rounded down to the nearest 0.05. The holdout confirms it and does not set it. The holdout score had been seen earlier in development, so the confirmation is not fully blind. That is why the threshold was not taken from it.

## Alternatives considered

- Accuracy: rejected. Predicting every transaction as legitimate scores 0.977, so it cannot fail a model that detects nothing.
- ROC-AUC: rejected. It is 0.997 in both windows and, as in the shop example, measures ranking only. It would pass a model whose alerts are mostly wrong at the operating cut-off.
- Precision or recall at the review budget: reported but not gated. They depend on the budget (200 reviews a day), which is a business setting that may change. They stay in the gate output.
- Threshold 0.90: rejected. It would have failed the validation window (0.897) and had been set just under the holdout score.

## Consequences

- A model must rank fraud well enough for AUPRC to stay at or above 0.85 on data it has never seen. The margin to the holdout score is 0.06.
- AUPRC depends on the fraud rate, so it cannot be compared across periods with different rates, such as the random split (0.18%) and the forward holdout (2.3%).
- The bootstrap resamples transactions as independent. Transactions that share accounts or time periods are not, so the intervals are probably too narrow.
- Revisit this decision when the holdout is refreshed or the fraud rate changes materially.
