"""Evidence for the gate metric and threshold (ADR).

Trains the model on the training window and reports metrics on the validation
window (steps 409-576, used to choose the threshold) and on the frozen holdout
(steps 577-718, used once to confirm it). Includes two baselines: a random
ranking and the legacy amount rule.
"""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from money_fraud.config import load_config
from money_fraud.data import load_paysim
from money_fraud.evaluate import bootstrap_interval
from money_fraud.features import GRAPH, add_graph_features, add_time_columns
from money_fraud.model import precision_at_k, train_model
from money_fraud.split import make_split


def summarise(name, sc, mask, probabilities, config, start_step, end_step):
    y = sc.isFraud.to_numpy()[mask]
    amount = sc.amount.to_numpy()[mask]
    budget = round(config["review_budget_per_day"] * (end_step - start_step) / 24)
    precision, recall = precision_at_k(y, probabilities, budget)
    low, high = bootstrap_interval(y, probabilities, config["seed"])

    flagged = amount >= config["legacy_threshold"]
    rule_precision = y[flagged].mean() if flagged.any() else float("nan")
    rule_recall = y[flagged].sum() / y.sum()

    print(f"\n{name}: {len(y):,} rows, {int(y.sum())} frauds")
    print(f"  fraud rate (AUPRC of a random ranking): {y.mean():.4f}")
    print(f"  accuracy of always predicting legitimate: {1 - y.mean():.4f}")
    print(f"  AUPRC: {average_precision_score(y, probabilities):.4f} (95% interval {low:.4f} to {high:.4f})")
    print(f"  ROC-AUC: {roc_auc_score(y, probabilities):.4f}")
    print(f"  precision@{budget}: {precision:.4f}   recall@{budget}: {recall:.4f}")
    print(f"  legacy rule (amount >= {config['legacy_threshold']:,}): "
          f"flags {int(flagged.sum())}, precision {rule_precision:.4f}, recall {rule_recall:.4f}")


def main():
    config = load_config()
    tx = load_paysim(config["raw_dir"], config["processed_dir"], config["csv_file"], config["kaggle_handle"])
    tx = add_graph_features(add_time_columns(tx))
    sc, tr, va, te, keep, trs = make_split(
        tx, config["last_step"], config["train_end"], config["valid_end"],
        config["scored_types"], config["neg_sample"], config["seed"],
    )
    model = train_model(sc.loc[trs, GRAPH], sc.isFraud.to_numpy()[trs], config["seed"], config["n_jobs"])

    for name, mask, start, end in [
        ("Validation (steps 409-576)", va, config["train_end"], config["valid_end"]),
        ("Frozen holdout (steps 577-718)", te, config["valid_end"], config["last_step"]),
    ]:
        probabilities = model.predict_proba(sc.loc[mask, GRAPH])[:, 1]
        summarise(name, sc, mask, probabilities, config, start, end)


if __name__ == "__main__":
    main()