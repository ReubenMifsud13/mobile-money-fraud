
"""Validate PaySim data and its frozen chronological holdout (Session 5)."""

import hashlib
import logging
import sys
from pathlib import Path

import pandas as pd
import pandera.pandas as pa

from money_fraud.config import load_config

logger = logging.getLogger(__name__)

TRANSACTION_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]

# Schema adapted from the existing processed PaySim dataset.
SCHEMA = pa.DataFrameSchema(
    {
        "step": pa.Column("int16", pa.Check.ge(1)),
        "type": pa.Column("category", pa.Check.isin(TRANSACTION_TYPES)),
        "amount": pa.Column("float64", pa.Check.ge(0)),
        "orig": pa.Column("int32", pa.Check.ge(0)),
        "dest": pa.Column("int32", pa.Check.ge(0)),
        "dest_is_merchant": pa.Column("bool"),
        "oldbalanceOrg": pa.Column("float64", pa.Check.ge(0)),
        "newbalanceOrig": pa.Column("float64", pa.Check.ge(0)),
        "oldbalanceDest": pa.Column("float64", pa.Check.ge(0)),
        "newbalanceDest": pa.Column("float64", pa.Check.ge(0)),
        "isFraud": pa.Column("int8", pa.Check.isin([0, 1])),
        "isFlaggedFraud": pa.Column("int8", pa.Check.isin([0, 1])),
    },
    strict=True,
    coerce=False,
)


def validate_file(path):
    """Check that the file follows the expected schema."""
    df = pd.read_parquet(path)
    return SCHEMA.validate(df, lazy=True)


def sha256(path):
    """Calculate the file's SHA-256 fingerprint."""
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check_split(data, holdout, config):
    """Check that the frozen holdout matches the declared time window."""
    problems = []
    first = config["holdout_start_step"]
    last = config["last_step"]

    if not holdout["step"].between(first, last).all():
        problems.append("Holdout contains transactions outside its time window")

    if data["step"].max() < last:
        problems.append("Source data does not cover the complete holdout window")

    # The source contains all periods, including the holdout.
    # Compare its holdout window with the frozen copy.
    expected = data.loc[data["step"].between(first, last)]
    if not expected.reset_index(drop=True).equals(holdout.reset_index(drop=True)):
        problems.append("Frozen holdout does not match the source data")

    return problems


def main():
    logging.basicConfig(level=logging.INFO)

    config = load_config()
    source_path = Path(config["processed_dir"]) / "05_paysim.parquet"
    holdout_path = Path(config["holdout_path"])

    valid = {}
    paths = [source_path, holdout_path]

    for path in paths:
        try:
            valid[path] = validate_file(path)
            logger.info("%s: %d rows valid", path, len(valid[path]))
        except (pa.errors.SchemaError, pa.errors.SchemaErrors) as err:
            logger.error("%s failed validation:\n%s", path, err)
        except (FileNotFoundError, OSError) as err:
            logger.error("Cannot read %s: %s", path, err)

    failed = len(valid) != len(paths)

    if not failed:
        problems = check_split(valid[source_path], valid[holdout_path], config)
        for problem in problems:
            logger.error("Split validation failed: %s", problem)
            failed = True

        actual = sha256(holdout_path)
        if actual != config["holdout_sha256"]:
            logger.error("Frozen holdout SHA-256 fingerprint changed")
            failed = True
        else:
            logger.info("Frozen holdout fingerprint matches")

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
