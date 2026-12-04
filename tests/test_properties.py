"""Property-based tests: rules that must hold for every input."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from money_fraud.features import CHAIN, GRAPH, RECEIVER, add_graph_features, add_time_columns
from money_fraud.model import train_model

# Largest amount the business could send, with headroom: a business bound, not a sample statistic.
MAX_AMOUNT = 1e9


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(0)
    n = 2000
    amount = rng.lognormal(mean=10, sigma=2, size=n)
    X = pd.DataFrame(
        {
            "type": pd.Categorical(rng.choice(["TRANSFER", "CASH_OUT"], n), categories=["TRANSFER", "CASH_OUT"]),
            "amount": amount,
            "hour": rng.integers(0, 24, n).astype(np.int8),
            "dest_prior_in": rng.integers(0, 50, n).astype(np.int32),
            "dest_prior_amt": rng.lognormal(8, 2, n),
            "dest_age_steps": rng.integers(0, 700, n).astype(np.int16),
            "chain_back": rng.integers(0, 2, n).astype(np.int8),
        }
    )
    y = ((amount > 2e5) & (X["chain_back"] == 1)).astype(int)
    return train_model(X[GRAPH], y, seed=3217, n_jobs=1)


@settings(max_examples=200, deadline=None)
@given(
    tx_type=st.sampled_from(["TRANSFER", "CASH_OUT"]),
    amount=st.floats(min_value=0.0, max_value=MAX_AMOUNT),
    hour=st.integers(min_value=0, max_value=23),
    prior_in=st.integers(min_value=0, max_value=10_000),
    prior_amt=st.floats(min_value=0.0, max_value=MAX_AMOUNT),
    age=st.integers(min_value=0, max_value=743),
    chain=st.integers(min_value=0, max_value=1),
)
def test_score_is_a_probability(model, tx_type, amount, hour, prior_in, prior_amt, age, chain):
    row = pd.DataFrame(
        {
            "type": pd.Categorical([tx_type], categories=["TRANSFER", "CASH_OUT"]),
            "amount": [amount],
            "hour": np.array([hour], dtype=np.int8),
            "dest_prior_in": np.array([prior_in], dtype=np.int32),
            "dest_prior_amt": [prior_amt],
            "dest_age_steps": np.array([age], dtype=np.int16),
            "chain_back": np.array([chain], dtype=np.int8),
        }
    )
    score = float(model.predict_proba(row[GRAPH])[0][1])
    assert 0.0 <= score <= 1.0


transactions = st.lists(
    st.tuples(
        st.integers(min_value=1, max_value=40),
        st.sampled_from(["TRANSFER", "CASH_OUT"]),
        st.integers(min_value=0, max_value=5),
        st.sampled_from([10.0, 20.0, 30.0, 40.0]),
    ),
    min_size=2,
    max_size=30,
)


@settings(max_examples=200, deadline=None)
@given(rows=transactions, data=st.data())
def test_features_do_not_look_ahead(rows, data):
    """Rows added later must not change the features of earlier rows."""
    rows = sorted(rows, key=lambda r: r[0])
    full = pd.DataFrame(rows, columns=["step", "type", "dest", "amount"])
    cut = data.draw(st.integers(min_value=1, max_value=len(full) - 1))

    columns = RECEIVER + CHAIN
    with_future = add_graph_features(add_time_columns(full))[columns].iloc[:cut]
    without_future = add_graph_features(add_time_columns(full.iloc[:cut]))[columns]

    pd.testing.assert_frame_equal(
        with_future.reset_index(drop=True), without_future.reset_index(drop=True)
    )