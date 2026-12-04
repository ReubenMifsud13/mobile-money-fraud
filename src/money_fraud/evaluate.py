"""Quality gate for the PaySim fraud model.

Exit codes: 0 pass, 1 metric below threshold, 2 frozen holdout changed,
3 required file missing or unsupported gate metric.

Usage: money-gate [--split holdout|random]
"""

import argparse
import hashlib
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from money_fraud.config import load_config
from money_fraud.data import load_paysim
from money_fraud.features import GRAPH, add_graph_features, add_time_columns
from money_fraud.logging_setup import setup_logging
from money_fraud.model import precision_at_k, train_model
from money_fraud.seed import set_seed
from money_fraud.split import make_split

logger = logging.getLogger(__name__)


def sha256(path):
    """Return the SHA-256 digest of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bootstrap_interval(y, probabilities, seed, rounds=1000):
    """Return the 95% bootstrap interval of average precision (row resampling)."""
    y = np.asarray(y)
    probabilities = np.asarray(probabilities)
    rng = np.random.default_rng(seed)
    values = []

    for _ in range(rounds):
        rows = rng.integers(0, len(y), len(y))
        if len(np.unique(y[rows])) == 2:
            values.append(average_precision_score(y[rows], probabilities[rows]))

    return np.percentile(values, [2.5, 97.5])


def random_split_masks(sc, tr, config, seed):
    """Return train and test masks for a random 80/20 split of the training period.

    The test rows are unsampled. The training rows keep every fraud and a
    seeded fraction of legitimate rows, as in the forward split.
    """
    labels = sc.isFraud.to_numpy()
    training_rows = np.flatnonzero(tr)
    fit_rows, test_rows = train_test_split(
        training_rows,
        test_size=0.20,
        random_state=seed,
        stratify=labels[training_rows],
    )

    rng = np.random.default_rng(seed)
    sampled_negatives = rng.random(len(sc)) < config["neg_sample"]

    train_mask = np.zeros(len(sc), dtype=bool)
    test_mask = np.zeros(len(sc), dtype=bool)
    train_mask[fit_rows] = (labels[fit_rows] == 1) | sampled_negatives[fit_rows]
    test_mask[test_rows] = True
    return train_mask, test_mask


def main(argv=None):
    parser = argparse.ArgumentParser(description="PaySim model quality gate")
    parser.add_argument("--split", choices=["holdout", "random"], default="holdout")
    args = parser.parse_args(argv)

    load_dotenv()
    setup_logging(os.environ.get("LOG_LEVEL", "INFO"))
    config = load_config()
    seed = config["seed"]
    set_seed(seed)

    holdout_path = Path(config["holdout_path"])
    source_path = Path(config["processed_dir"]) / "05_paysim.parquet"

    # The gate must not run against a missing or modified holdout.
    if not holdout_path.exists() or not source_path.exists():
        logger.error("A required data file is missing")
        sys.exit(3)

    if sha256(holdout_path) != config["holdout_sha256"]:
        logger.error("Holdout fingerprint changed")
        sys.exit(2)

    tx = load_paysim(
        config["raw_dir"],
        config["processed_dir"],
        config["csv_file"],
        config["kaggle_handle"],
    )
    tx = add_graph_features(add_time_columns(tx))

    # The scored window must contain exactly the rows of the frozen holdout.
    frozen_rows = len(pd.read_parquet(holdout_path, columns=["step"]))
    window_rows = int(
        ((tx.step > config["valid_end"]) & (tx.step <= config["last_step"])).sum()
    )
    if frozen_rows != window_rows:
        logger.error(
            "Frozen holdout and scored window differ (%d vs %d rows)",
            frozen_rows,
            window_rows,
        )
        sys.exit(2)

    sc, tr, va, te, keep, trs = make_split(
        tx,
        config["last_step"],
        config["train_end"],
        config["valid_end"],
        config["scored_types"],
        config["neg_sample"],
        seed,
    )

    if args.split == "holdout":
        train_mask, test_mask = trs, te
        label = "forward holdout (steps 577-718)"
    else:
        train_mask, test_mask = random_split_masks(sc, tr, config, seed)
        label = "random 20% of the training period (steps 1-408)"

    model = train_model(
        sc.loc[train_mask, GRAPH],
        sc.isFraud.to_numpy()[train_mask],
        seed,
        config["n_jobs"],
    )

    y = sc.isFraud.to_numpy()[test_mask]
    probabilities = model.predict_proba(sc.loc[test_mask, GRAPH])[:, 1]

    metrics = {
        "average_precision": average_precision_score(y, probabilities),
        "roc_auc": roc_auc_score(y, probabilities),
    }
    low, high = bootstrap_interval(y, probabilities, seed)

    print(f"\nEvaluation: {label}")
    print(f"Training rows used: {train_mask.sum():,}")
    print(f"Evaluation rows: {len(y):,}")
    print(f"Fraud prevalence (average precision of a random ranking): {y.mean():.6f}")
    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")
    print(f"95% bootstrap interval (average precision): {low:.6f} to {high:.6f}")

    if args.split == "holdout":
        budget = round(
            config["review_budget_per_day"]
            * (config["last_step"] - config["valid_end"])
            / 24
        )
        precision, recall = precision_at_k(y, probabilities, budget)
        print(f"precision@budget ({budget}): {precision:.6f}")
        print(f"recall@budget ({budget}): {recall:.6f}")

    metric, threshold = config["gate_metric"], config["gate_threshold"]
    if metric not in metrics:
        logger.error("Unsupported gate metric: %s", metric)
        sys.exit(3)

    value = metrics[metric]
    if value < threshold:
        print(f"GATE FAIL: {metric} {value:.6f} < {threshold:.2f}")
        sys.exit(1)

    print(f"GATE PASS: {metric} {value:.6f} >= {threshold:.2f}")
    sys.exit(0)


if __name__ == "__main__":
    main()