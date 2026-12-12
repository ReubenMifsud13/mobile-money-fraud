cat > docs/monitoring_plan.md <<'EOF'
# Monitoring plan: money_fraud

![Drift and performance per day](monitoring_plan.png)

The chart shows, for each day from step 409 to 718, the PSI of the transaction amount and of the model score against the training window, and the AUPRC of that day. The line at 0.85 is the gate threshold.

## What is watched

| Signal | Why | Alert |
|---|---|---|
| PSI of the transaction amount, daily | The input data has shifted | 0.25 or more |
| PSI of the model score, daily | The model's behaviour has shifted | Warning only, see below |
| AUPRC over each 7-day window | The model has become worse | Below 0.85, the gate threshold |
| Latency (p95), volume | The service is healthy | Existing Grafana dashboard |

## What the data showed

- The amount PSI stayed between 0.000 and 0.025. The input data was stable.
- The score PSI was above 0.25 on 8 of 13 days while AUPRC stayed near 0.9. Measured against the training window, it raises a false alarm on most days, so it is a warning and not an alert. In production its reference should be scores on data the model was not fitted on.
- The daily AUPRC fell below 0.85 once (day 22, 0.8205). Daily volume ranged from 3,700 to 24,400 transactions with about 250 frauds a day, so the daily fraud share moves between 1% and 7%, and AUPRC moves with it. A single day is therefore not an alert. The alert uses a 7-day window.

## Labels arrive late

A fraud is confirmed days after the transaction, so AUPRC for a window can only be calculated once its labels are in. The PSI of the amount needs no labels. It is the early signal, and AUPRC is the confirmation.

## Retrain trigger

Retrain when the amount PSI is 0.25 or more on two consecutive days, or when the weekly AUPRC is below 0.85. A retrained model is trained on a window that includes recent data, must pass the gate, and is registered as a challenger. It becomes champion only after the owner has compared it with the current champion on the frozen holdout and recorded why.

## Who may move the champion

The model owner moves the alias, and a second person reviews the change first. The reason is written in the change. The rollback is `make champion V=<version>`, then a check of `/ready`.
EOF
sed -i 's/of the amount and receiver-history features each day/of the amount and of the model score each day/' docs/model_card.md
grep -n "PSI" docs/model_card.md