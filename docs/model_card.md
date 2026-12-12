# Model card: money_fraud, version 1

Registered model `money_fraud`, version 1, alias `champion`. Trained by run `aeb1dffb15ef48fda8096bb9d473421b` (code version 0.6.0). The run records the git commit, the data fingerprints and the gate result as tags.

## Intended use

- Ranks TRANSFER and CASH_OUT transactions by fraud probability, so that fraud analysts review the highest scores first. The review budget is 200 transactions a day.
- Not for automatic blocking of accounts or payments. A person decides.
- Not for judging customers or staff, and not for credit decisions. If scores start to drive credit decisions, the system must be reclassified under the EU AI Act and this card rewritten.
- Built and used by the same organisation, which is therefore both provider and deployer. As a fraud-detection system it falls under the exclusion in Annex III 5(b) and is not classed as high-risk.

## Data

- PaySim, a synthetic mobile-money simulation (Kaggle `ealaxi/paysim1`): 6,362,620 transactions over 743 hourly steps. It contains no real customers.
- Only TRANSFER and CASH_OUT are scored. Steps 719 to 743 are excluded because they contain only fraud.
- Training: steps 1 to 408, 2,615,822 scored rows. The model fits every fraud and a seeded 10% of legitimate rows (266,352 rows).
- Validation: steps 409 to 576, 86,634 rows. Used to set the gate threshold.
- Frozen holdout: steps 577 to 718, 67,657 scored rows, 1,544 frauds (2.28%). SHA-256 of the holdout file: `76d9942e5eb3db643bc6a5ac0d1fe93b995faa7b49e8765f5e8b28da439acca1`. The processed dataset fingerprint is in the run tag `data_sha256`.
- Seven features, all available at the moment of the transaction: type, amount, hour, how many payments the receiver has had before, their total, the receiver's age in steps, and whether a matching transfer arrived in the same step.

## Metrics

Measured on the frozen holdout.

| Measure | Value |
|---|---|
| AUPRC (gate metric) | 0.9139, 95% bootstrap interval 0.9039 to 0.9228 |
| Gate threshold | 0.85, set from validation (AUPRC 0.8973, interval 0.8867 to 0.9066), see ADR 0001 |
| Baseline: random ranking | 0.0228 (the fraud rate) |
| Precision at the review budget (1,183 reviews) | 0.936 |
| Recall at the review budget | 0.717 |
| Old rule, amount of 200,000 or more | precision 0.037, recall 0.684 |
| ROC-AUC (reported, not gated) | 0.997 |

Version 2 (20% of legitimate rows kept) scores 0.9143. The difference is far inside the interval, so the holdout cannot tell the two versions apart.

## Limitations

- The data is simulated and its fraud pattern is simple: fraud occurs only in TRANSFER and CASH_OUT, often as a transfer followed by a cash-out of the same amount. Real fraud is more varied, and these scores do not transfer to real traffic.
- About 28% of the frauds in the holdout are not in the top 1,183 reviewed transactions.
- The model relies on receiver history. A new receiver has none, and the history in the running service lives in memory and returns to the registered snapshot on every restart.
- The bootstrap intervals treat transactions as independent. Transactions that share accounts or hours are not, so the true uncertainty is larger.
- AUPRC depends on the fraud rate, so it cannot be compared across periods with different rates.

## Monitoring

- Already running: Prometheus and Grafana track request volume, latency and the histogram of amounts.
- Proposed: the population stability index (PSI) of the amount and receiver-history features each day, and AUPRC on each period once its labels arrive, plotted on one time axis. Fraud labels arrive late, so the metric lags the drift signal.
- Alert when PSI is above 0.25, or when a period's AUPRC is below the gate threshold of 0.85.
- Retrain when an alert lasts for two consecutive periods.

## Rollback

- Move the alias and restart the API: `make champion V=<version>`. Allow about 30 seconds, then check that `curl localhost:8888/ready` shows the intended version.
- Every stored prediction names the version that made it, so a rollback can be checked in the `predictions` table.
- Only the model owner may move the champion alias, and the reason is recorded in the change.