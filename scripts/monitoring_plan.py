"""Drift and performance per day, on one time axis (Entry 2 monitoring plan).

Trains the model on the training window, then scores steps 409-718 one day (24 steps) at a time.
Per day it reports the population stability index (PSI) against the training window for the amount
and the model score, and the AUPRC of that day. Receiver history is left out on purpose: it counts
earlier payments, so it grows with time by design and would raise a false alarm.
Writes docs/monitoring_plan.png and prints the table.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from money_fraud.config import load_config  # noqa: E402
from money_fraud.data import load_paysim  # noqa: E402
from money_fraud.features import GRAPH, add_graph_features, add_time_columns  # noqa: E402
from money_fraud.model import train_model  # noqa: E402
from money_fraud.split import make_split  # noqa: E402

PSI_ALERT = 0.25
OUTPUT = Path("docs/monitoring_plan.png")


def psi(reference, current, bins=10):
    """Population stability index of current against reference, with bins from the reference deciles."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(reference, edges)[0] / len(reference)
    actual = np.histogram(current, edges)[0] / len(current)
    expected, actual = np.clip(expected, 1e-4, None), np.clip(actual, 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def main():
    config = load_config()
    tx = load_paysim(config["raw_dir"], config["processed_dir"], config["csv_file"], config["kaggle_handle"])
    tx = add_graph_features(add_time_columns(tx))
    sc, tr, va, te, keep, trs = make_split(
        tx, config["last_step"], config["train_end"], config["valid_end"],
        config["scored_types"], config["neg_sample"], config["seed"],
    )
    labels = sc.isFraud.to_numpy()
    model = train_model(sc.loc[trs, GRAPH], labels[trs], config["seed"], config["n_jobs"])

    reference = sc.loc[tr]
    reference_score = model.predict_proba(reference[GRAPH])[:, 1]

    later = sc.loc[va | te].copy()
    later["score"] = model.predict_proba(later[GRAPH])[:, 1]
    later["day"] = (later.step - 1) // 24 + 1

    rows = []
    for day, part in later.groupby("day"):
        rows.append({
            "day": int(day),
            "window": "validation" if part.step.max() <= config["valid_end"] else "holdout",
            "rows": len(part),
            "frauds": int(part.isFraud.sum()),
            "psi_amount": psi(reference.amount, part.amount),
            "psi_score": psi(reference_score, part.score),
            "auprc": average_precision_score(part.isFraud, part.score) if part.isFraud.sum() else np.nan,
        })
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(table.day, table.psi_amount, marker="o", color="#2a6f97", label="PSI, amount")
    ax.plot(table.day, table.psi_score, marker="s", color="#7b6d8d", label="PSI, model score")
    ax.axhline(PSI_ALERT, color="#2a6f97", linestyle="--", linewidth=1)
    ax.text(table.day.min(), PSI_ALERT + 0.01, f"PSI alert {PSI_ALERT}", color="#2a6f97", fontsize=8)
    ax.set_xlabel("Day (24 hourly steps)")
    ax.set_ylabel("PSI against the training window")
    ax.set_ylim(0, max(0.4, table.psi_score.max() * 1.2, table.psi_amount.max() * 1.2))

    right = ax.twinx()
    right.plot(table.day, table.auprc, marker="D", color="#c1440e", label="AUPRC per day")
    right.axhline(config["gate_threshold"], color="#c1440e", linestyle="--", linewidth=1)
    right.text(table.day.min(), config["gate_threshold"] + 0.005, f"AUPRC alert {config['gate_threshold']}",
               color="#c1440e", fontsize=8)
    right.set_ylabel("AUPRC")
    right.set_ylim(0.5, 1.0)

    first_holdout = table.loc[table.window == "holdout", "day"].min()
    ax.axvline(first_holdout - 0.5, color="grey", linewidth=1)
    ax.text(first_holdout - 0.45, ax.get_ylim()[1] * 0.93, "frozen holdout", color="grey", fontsize=8)

    lines = ax.get_legend_handles_labels()[0] + right.get_legend_handles_labels()[0]
    names = ax.get_legend_handles_labels()[1] + right.get_legend_handles_labels()[1]
    ax.legend(lines, names, loc="lower left", fontsize=8)
    ax.set_title("Drift and performance on one time axis")
    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=160)
    print(f"\nChart written to {OUTPUT}")


if __name__ == "__main__":
    main()