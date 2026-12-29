"""The most important property: the model must never see the future."""
import math
from datetime import date

import pytest
from pyspark.ml.linalg import Vectors

from src.data_cleaning import clean
from src.repeat_purchase import auc, build_dataset, confusion_scores, weight_count

BEFORE = [
    ("1", "20001", "MUG", 1, "5/1/2011 10:00", 30.0, "STAYS"),
    ("2", "20001", "MUG", 1, "6/1/2011 10:00", 10.0, "STAYS"),
    ("3", "20001", "MUG", 1, "6/1/2011 10:00", 10.0, "LEAVES"),
]
AFTER = [("4", "20001", "MUG", 1, "12/9/2011 10:00", 999.0, "STAYS"),
         ("5", "20001", "MUG", 1, "12/9/2011 10:00", 10.0, "NEW")]


@pytest.fixture(scope="module")
def dataset(spark, make_raw):
    table, cutoff = build_dataset(spark, clean(make_raw(BEFORE + AFTER)))
    assert cutoff == date(2011, 9, 10)                          # 90 days before 9 December
    return {r.CustomerID: r for r in table.collect()}


def test_label_is_buying_after_the_cutoff(dataset):
    assert {c: r.label for c, r in dataset.items()} == {"STAYS": 1.0, "LEAVES": 0.0}


def test_features_ignore_orders_after_the_cutoff(dataset):
    stays = dataset["STAYS"]
    assert stays.Monetary == pytest.approx(math.log1p(40.0))    # not 1,039
    assert stays.Frequency == pytest.approx(math.log1p(2))


def test_sale_cancelled_after_the_cutoff_still_counts_as_known_then(spark, make_raw):
    late_cancel = ("C9", "20001", "MUG", -1, "10/1/2011 10:00", 10.0, "LEAVES")
    table, _ = build_dataset(spark, clean(make_raw(BEFORE + AFTER + [late_cancel])))
    assert "LEAVES" in {r.CustomerID for r in table.collect()}


def test_confusion_scores(spark):
    pairs = [(1.0, 1.0)] * 3 + [(0.0, 1.0)] + [(1.0, 0.0)] * 2 + [(0.0, 0.0)] * 4
    scores = confusion_scores(spark.createDataFrame(pairs, ["label", "prediction"]))
    assert scores["accuracy"] == pytest.approx(0.7)
    assert scores["precision"] == pytest.approx(0.75)
    assert scores["recall"] == pytest.approx(0.6)


def test_auc_uses_the_probability(spark):
    """A perfect ranking by probability must score 1.0 even if the raw outputs mislead."""
    rows = [(1.0, Vectors.dense(0.1, 0.9), Vectors.dense(-9.0, 1.0)),
            (0.0, Vectors.dense(0.8, 0.2), Vectors.dense(5.0, 2.0))]
    assert auc(spark.createDataFrame(rows, ["label", "probability", "rawPrediction"])) == 1.0


def test_weight_count():
    assert weight_count([13, 32, 16, 8, 2]) == 1130
