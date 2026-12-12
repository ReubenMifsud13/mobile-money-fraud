"""Train the fraud model and record the run in MLflow (Session 6, Stage 14).

money-train                  forward split: train to step 408, score the frozen holdout (the model that ships)
money-train --split random   random 80/20 split of the training period, recorded for comparison
money-train --neg-sample 0.2 override the share of legitimate training rows kept
MLFLOW_TRACKING_URI=none     train without recording the run (CI, where no server exists)
"""

import argparse
import contextlib
import logging
import os
import subprocess
import sys
from pathlib import Path

import mlflow
from dotenv import load_dotenv

from money_fraud.config import load_config
from money_fraud.data import load_paysim
from money_fraud.evaluate import bootstrap_interval, random_split_masks, sha256
from money_fraud.features import GRAPH, add_graph_features, add_time_columns
from money_fraud.logging_setup import setup_logging
from money_fraud.model import LGB_PARAMS, fit_eval, save_model
from money_fraud.seed import set_seed
from money_fraud.serving import ReceiverState
from money_fraud.split import make_split

logger = logging.getLogger(__name__)

LAST_RUN = "models/last_run_id"


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def git_state():
    """Return the current commit and whether tracked files differ from it.

    A run from a dirty tree cannot be rebuilt from its commit, so it is recorded
    as such and money-registry refuses to register it.
    """
    try:
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
        return git("rev-parse", "HEAD"), str(dirty).lower()
    except (OSError, subprocess.CalledProcessError):
        return "unknown", "unknown"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the fraud model and track the run in MLflow.")
    parser.add_argument("--split", choices=["holdout", "random"], default="holdout")
    parser.add_argument("--neg-sample", type=float, help="override neg_sample from config.yaml")
    args = parser.parse_args(argv)

    load_dotenv()
    setup_logging(os.environ.get("LOG_LEVEL", "INFO"))

    try:
        config = load_config()
        if args.neg_sample is not None:
            config["neg_sample"] = args.neg_sample
        seed = config["seed"]
        set_seed(seed)

        raw_dir = os.environ.get("RAW_DIR", config["raw_dir"])
        processed_dir = os.environ.get("PROCESSED_DIR", config["processed_dir"])
        model_path = os.environ.get("MODEL_PATH", config["model_path"])
        state_path = os.environ.get("STATE_PATH", config["state_path"])

        uri = os.environ.get("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"])
        if uri.lower() == "none":
            logger.warning("Tracking is off: this run is not recorded")
            run_context = contextlib.nullcontext()
        else:
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(config["mlflow"]["experiment"])
            run_context = mlflow.start_run()

        with run_context as run:
            tx = load_paysim(raw_dir, processed_dir, config["csv_file"], config["kaggle_handle"])
            tx = add_graph_features(add_time_columns(tx))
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
                window_steps = config["last_step"] - config["valid_end"]
            else:
                train_mask, test_mask = random_split_masks(sc, tr, config, seed)
                window_steps = config["train_end"]
            budget = round(config["review_budget_per_day"] * window_steps / 24)

            model, probabilities, result = fit_eval(
                sc, train_mask, test_mask, GRAPH, "+ both (who pays whom)", budget, seed, config["n_jobs"]
            )
            y = sc.isFraud.to_numpy()[test_mask]
            low, high = bootstrap_interval(y, probabilities, seed)
            metrics = {
                "average_precision": result["AUPRC"],
                "roc_auc": result["ROC-AUC"],
                "precision_at_budget": result["precision@budget"],
                "recall_at_budget": result["recall@budget"],
                "fraud_rate": y.mean(),
                "ap_ci_low": low,
                "ap_ci_high": high,
            }
            metrics = {name: float(value) for name, value in metrics.items()}
            passed = metrics[config["gate_metric"]] >= config["gate_threshold"]
            logger.info(
                "%s split: %s %.4f, gate %s",
                args.split,
                config["gate_metric"],
                metrics[config["gate_metric"]],
                "passed" if passed else "failed",
            )

            if args.split == "holdout":
                save_model(model, model_path)
                logger.info("Model saved to %s", model_path)
                state = ReceiverState.from_history(tx[tx.step <= config["valid_end"]])
                Path(state_path).parent.mkdir(parents=True, exist_ok=True)
                state.to_frame().to_parquet(state_path, index=False)
                logger.info("Receiver memory saved to %s (%d receivers)", state_path, len(state.accounts))

            if run is None:
                return

            mlflow.log_params({
                "split": args.split,
                "seed": seed,
                "neg_sample": config["neg_sample"],
                "train_end": config["train_end"],
                "valid_end": config["valid_end"],
                "last_step": config["last_step"],
                "train_rows": int(train_mask.sum()),
                "test_rows": int(test_mask.sum()),
                "review_budget": budget,
                **{f"lgb_{name}": value for name, value in LGB_PARAMS.items()},
            })
            mlflow.log_metrics({f"{args.split}_{name}": value for name, value in metrics.items()})

            commit, dirty = git_state()
            source_path = Path(processed_dir) / "05_paysim.parquet"
            mlflow.set_tags({
                "split": args.split,
                "git_commit": commit,
                "git_dirty": dirty,
                "data_sha256": sha256(source_path),
                "holdout_sha256": sha256(config["holdout_path"]),
                "gate_metric": config["gate_metric"],
                "gate_threshold": config["gate_threshold"],
                "gate_passed": str(passed).lower(),
            })
            logged = mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")
            mlflow.set_tag("model_uri", logged.model_uri)
            if args.split == "holdout":
                # The receiver memory belongs to the model: the API loads both from the registry.
                mlflow.log_artifact(state_path, artifact_path="receiver_state")

            Path(LAST_RUN).parent.mkdir(parents=True, exist_ok=True)
            Path(LAST_RUN).write_text(run.info.run_id)
            logger.info("Run %s recorded in MLflow", run.info.run_id)
    except Exception:
        logger.exception("Training failed")
        sys.exit(1)


if __name__ == "__main__":
    main()