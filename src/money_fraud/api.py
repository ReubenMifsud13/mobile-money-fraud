import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import mlflow
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from money_fraud.config import load_config
from money_fraud.db import save_prediction
from money_fraud.logging_setup import setup_logging
from money_fraud.metrics import INPUTS, LATENCY, PREDICTIONS
from money_fraud.serving import ReceiverState, score

load_dotenv()
setup_logging(os.environ.get("LOG_LEVEL", "INFO"))

logger = logging.getLogger(__name__)
config = load_config()

APP_VERSION = os.environ.get("APP_VERSION", "dev")

# The model and its receiver memory are loaded together, so a rollback cannot mix versions.
state = {"model": None, "receivers": None, "model_version": None}


def load_model(uri):
    """Return the model, its receiver memory and a version label for the model named by uri.

    A registry alias (models:/name@alias) is resolved to a version, so the API knows what it serves.
    A file path loads a local model, for working offline and for tests.
    """
    if not uri.startswith("models:/"):
        path = os.environ.get("STATE_PATH", config["state_path"])
        return joblib.load(uri), ReceiverState.from_frame(pd.read_parquet(path)), f"file:{uri}"

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"]))
    name, alias = uri.removeprefix("models:/").split("@")
    version = mlflow.MlflowClient().get_model_version_by_alias(name, alias)
    model = mlflow.sklearn.load_model(f"models:/{name}/{version.version}")
    path = mlflow.artifacts.download_artifacts(
        run_id=version.run_id, artifact_path="receiver_state/receiver_state.parquet"
    )
    return model, ReceiverState.from_frame(pd.read_parquet(path)), f"{name}/{version.version}"


def load_until_ready(uri, wait=5):
    """Load in the background so /health answers at once; retry until the registry answers."""
    while state["model"] is None:
        try:
            model, receivers, version = load_model(uri)
            state["receivers"] = receivers
            state["model_version"] = version
            state["model"] = model
            logger.info(
                "Serving %s (from %s), %d receivers, app version %s",
                version, uri, len(receivers.accounts), APP_VERSION,
            )
        except Exception as error:
            logger.warning("No model loaded yet, retrying in %d s: %s", wait, error)
            time.sleep(wait)


@asynccontextmanager
async def lifespan(app):
    uri = os.environ.get("MODEL_URI", f"models:/{config['mlflow']['model_name']}@champion")
    threading.Thread(target=load_until_ready, args=(uri,), daemon=True).start()
    yield


app = FastAPI(title="Mobile-money fraud scoring", lifespan=lifespan)


class Transaction(BaseModel):
    step: int = Field(ge=1)
    type: Literal["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
    amount: float = Field(ge=0, allow_inf_nan=False)
    dest: int = Field(ge=0)


@app.get("/health")
def health():
    """Liveness: is the process running?"""
    return {"status": "ok"}


@app.get("/ready")
def ready(response: Response):
    """Readiness: can it score? Only once a model and its receiver memory are loaded."""
    if state["model"] is None:
        response.status_code = 503
        return {"ready": False, "model_version": None}
    return {
        "ready": True,
        "model_version": state["model_version"],
        "app_version": APP_VERSION,
        "receivers": len(state["receivers"].accounts),
    }


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/score")
def score_transaction(tx: Transaction):
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="No model loaded")

    model, receivers, version = state["model"], state["receivers"], state["model_version"]

    try:
        feats = receivers.observe(tx.step, tx.type, tx.amount, tx.dest)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error

    # Only TRANSFER and CASH_OUT receive fraud scores.
    if tx.type not in config["scored_types"]:
        save_prediction(tx.step, tx.type, tx.amount, tx.dest, None, version)
        return {"scored": False, "probability_fraud": None, "model_version": version}

    with LATENCY.time():
        probability = score(model, feats, config["scored_types"])
        save_prediction(tx.step, tx.type, tx.amount, tx.dest, probability, version)

    PREDICTIONS.inc()
    INPUTS.observe(tx.amount)
    logger.info(
        "step=%d type=%s amount=%.2f probability=%.4f model=%s",
        tx.step, tx.type, tx.amount, probability, version,
    )

    return {"scored": True, "probability_fraud": round(probability, 4), "model_version": version}