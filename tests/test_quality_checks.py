"""Tests for the pipeline checks: schema, split validation and the gate's exit codes."""

import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from money_fraud import evaluate
from money_fraud.config import load_config
from money_fraud.validate import SCHEMA, check_split


def make_rows(steps):
    """Build valid PaySim rows with the dtypes of the processed dataset."""
    n = len(steps)
    return pd.DataFrame(
        {
            "step": pd.Series(steps, dtype="int16"),
            "type": pd.Series(["TRANSFER"] * n, dtype="category"),
            "amount": pd.Series([10.0] * n, dtype="float64"),
            "orig": pd.Series(range(n), dtype="int32"),
            "dest": pd.Series(range(n, 2 * n), dtype="int32"),
            "dest_is_merchant": pd.Series([False] * n, dtype="bool"),
            "oldbalanceOrg": pd.Series([100.0] * n, dtype="float64"),
            "newbalanceOrig": pd.Series([90.0] * n, dtype="float64"),
            "oldbalanceDest": pd.Series([0.0] * n, dtype="float64"),
            "newbalanceDest": pd.Series([10.0] * n, dtype="float64"),
            "isFraud": pd.Series([0] * n, dtype="int8"),
            "isFlaggedFraud": pd.Series([0] * n, dtype="int8"),
        }
    )


def test_schema_accepts_valid_rows():
    SCHEMA.validate(make_rows([1, 2, 3]), lazy=True)


def test_schema_accepts_zero_amount():
    rows = make_rows([1])
    rows["amount"] = 0.0
    SCHEMA.validate(rows, lazy=True)


@pytest.mark.parametrize(
    "column, value",
    [("amount", -1.0), ("isFraud", 2), ("oldbalanceOrg", -5.0)],
)
def test_schema_rejects_invalid_values(column, value):
    rows = make_rows([1, 2])
    rows.loc[0, column] = value
    with pytest.raises(SchemaErrors):
        SCHEMA.validate(rows, lazy=True)


def test_schema_rejects_unknown_transaction_type():
    rows = make_rows([1])
    rows["type"] = pd.Series(["REFUND"], dtype="category")
    with pytest.raises(SchemaErrors):
        SCHEMA.validate(rows, lazy=True)


def test_schema_rejects_extra_column():
    rows = make_rows([1])
    rows["extra"] = 1
    with pytest.raises(SchemaErrors):
        SCHEMA.validate(rows, lazy=True)


CONFIG = {"holdout_start_step": 3, "last_step": 5}


def test_check_split_accepts_matching_holdout():
    data = make_rows([1, 2, 3, 4, 5])
    holdout = data[data.step >= 3]
    assert check_split(data, holdout, CONFIG) == []


def test_check_split_flags_rows_before_the_window():
    data = make_rows([1, 2, 3, 4, 5])
    problems = check_split(data, data[data.step >= 2], CONFIG)
    assert any("outside its time window" in p for p in problems)


def test_check_split_flags_modified_holdout():
    data = make_rows([1, 2, 3, 4, 5])
    holdout = data[data.step >= 3].copy()
    holdout.loc[holdout.index[0], "amount"] = 999.0
    problems = check_split(data, holdout, CONFIG)
    assert any("does not match the source data" in p for p in problems)


def gate_config(tmp_path, holdout_bytes):
    source = tmp_path / "05_paysim.parquet"
    source.write_bytes(b"placeholder")
    holdout = tmp_path / "holdout.parquet"
    if holdout_bytes is not None:
        holdout.write_bytes(holdout_bytes)
    return {**load_config(), "processed_dir": str(tmp_path), "holdout_path": str(holdout)}


def test_gate_exits_2_when_holdout_changes(tmp_path, monkeypatch):
    config = gate_config(tmp_path, b"altered holdout")
    monkeypatch.setattr(evaluate, "load_config", lambda: config)
    with pytest.raises(SystemExit) as raised:
        evaluate.main(["--split", "holdout"])
    assert raised.value.code == 2


def test_gate_exits_3_when_holdout_is_missing(tmp_path, monkeypatch):
    config = gate_config(tmp_path, None)
    monkeypatch.setattr(evaluate, "load_config", lambda: config)
    with pytest.raises(SystemExit) as raised:
        evaluate.main(["--split", "holdout"])
    assert raised.value.code == 3