import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_cleaning import SCHEMA, parse_dates
from src.spark_session import get_spark


@pytest.fixture(scope="session")
def spark():
    session = get_spark("Tests", cores=2)
    yield session
    session.stop()


@pytest.fixture(scope="session")
def make_raw(spark):
    """Build a raw table from short tuples:
    (invoice, stock code, description, quantity, date, price, customer[, country])."""
    def build(rows):
        full = [(*r, "United Kingdom") if len(r) == 7 else r for r in rows]
        return parse_dates(spark.createDataFrame(full, SCHEMA))
    return build
