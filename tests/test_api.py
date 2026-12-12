"""API tests with a local model file, so make ci needs no registry."""

import time

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from money_fraud import api
from money_fraud.features import GRAPH
from money_fraud.model import train_model
from money_fraud.serving import ReceiverState

TRANSACTION = {"step": 10, "type": "TRANSFER", "amount": 250.0, "dest": 7}


@pytest.fixture
def local_model(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    n = 1000
    X = pd.DataFrame(
        {
            "type": pd.Categorical(rng.choice(["TRANSFER", "CASH_OUT"], n), categories=["TRANSFER", "CASH_OUT"]),
            "amount": rng.lognormal(8, 2, n),
            "hour": rng.integers(0, 24, n).astype(np.int8),
            "dest_prior_in": rng.integers(0, 20, n).astype(np.int32),
            "dest_prior_amt": rng.lognormal(8, 2, n),
            "dest_age_steps": rng.integers(0, 700, n).astype(np.int16),
            "chain_back": rng.integers(0, 2, n).astype(np.int8),
        }
    )
    y = rng.integers(0, 2, n)
    joblib.dump(train_model(X[GRAPH], y, seed=1, n_jobs=1), tmp_path / "model.joblib")
    history = pd.DataFrame({"step": [1, 2], "type": ["TRANSFER", "CASH_OUT"], "dest": [7, 8], "amount": [100.0, 50.0]})
    ReceiverState.from_history(history).to_frame().to_parquet(tmp_path / "state.parquet", index=False)

    monkeypatch.setenv("MODEL_URI", str(tmp_path / "model.joblib"))
    monkeypatch.setenv("STATE_PATH", str(tmp_path / "state.parquet"))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    api.state.update(model=None, receivers=None, model_version=None)


def wait_until_ready(client, seconds=10):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if client.get("/ready").status_code == 200:
            return
        time.sleep(0.1)
    pytest.fail("API did not become ready")


def test_ready_reports_the_model_and_score_returns_a_probability(local_model):
    with TestClient(api.app) as client:
        wait_until_ready(client)
        ready = client.get("/ready").json()
        assert ready["ready"] is True
        assert ready["model_version"].startswith("file:")

        answer = client.post("/score", json=TRANSACTION).json()
        assert answer["scored"] is True
        assert 0.0 <= answer["probability_fraud"] <= 1.0
        assert answer["model_version"] == ready["model_version"]


def test_unscored_types_get_no_probability(local_model):
    with TestClient(api.app) as client:
        wait_until_ready(client)
        answer = client.post("/score", json={**TRANSACTION, "type": "PAYMENT"}).json()
        assert answer["scored"] is False
        assert answer["probability_fraud"] is None


def test_earlier_step_is_refused(local_model):
    with TestClient(api.app) as client:
        wait_until_ready(client)
        assert client.post("/score", json=TRANSACTION).status_code == 200
        assert client.post("/score", json={**TRANSACTION, "step": 3}).status_code == 409


def test_alive_but_not_ready_without_a_model(local_model, monkeypatch):
    monkeypatch.setenv("MODEL_URI", "/nonexistent/model.joblib")
    with TestClient(api.app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.post("/score", json=TRANSACTION).status_code == 503