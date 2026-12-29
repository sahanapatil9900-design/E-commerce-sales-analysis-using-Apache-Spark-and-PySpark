"""Checks that the saved results still match the numbers printed in the report."""
import pytest

from src import config
from src.results import load

pytestmark = pytest.mark.skipif(not (config.RESULTS / "repeat_purchase.json").exists(),
                                reason="run `python main.py` first")


def test_cleaning():
    r = load("cleaning")
    assert r["audit"]["rows"] == 541909
    assert r["audit"]["missing_customer"] == 135080
    assert r["audit"]["cancelled_lines"] == 9288
    assert [s["rows"] for s in r["steps"]] == [541909, 536641, 524877, 522504, 519795]
    assert r["reversed"]["unmatched_value"] == pytest.approx(90066, abs=1)
    assert r["largest_reversed_sales"][0]["Quantity"] == 80995


def test_sales():
    r = load("sales_analytics")
    assert r["kpi"]["revenue"] == pytest.approx(9860985.30)
    assert r["kpi"]["orders"] == 19693
    assert r["kpi"]["average_order"] == 500.74
    assert r["sales_by_country"][0]["SharePct"] == pytest.approx(84.8, abs=0.05)
    autumn = sum(m["Revenue"] for m in r["monthly_sales"]
                 if m["Month"] in ("2011-09", "2011-10", "2011-11"))
    assert 100 * autumn / r["kpi"]["revenue"] == pytest.approx(35.8, abs=0.05)


def test_hive_total_equals_spark_total():
    hive = load("hive_warehouse")
    assert hive["revenue"] == load("sales_analytics")["kpi"]["revenue"]
    assert (hive["rows"], hive["partitions"], hive["files_read_for_one_month"]) == (519795, 13, 1)


def test_segments():
    champions = load("customer_segmentation")["customer_segments"][0]
    assert champions["Segment"] == "Champions"
    assert champions["Customers"] == 701
    assert (champions["CustomerPct"], champions["RevenuePct"]) == (16.2, 64.3)


def test_basket_rules():
    r = load("market_basket")
    assert (r["baskets"], r["rules"]) == (16445, 93)


def test_models():
    r = load("repeat_purchase")
    assert (r["dataset"]["customers"], r["dataset"]["weights"]) == (3364, 1130)
    auc = {m["model"]: m["auc"] for m in r["model_comparison"]}
    assert auc["Logistic Regression"] == pytest.approx(0.749, abs=0.005)
    assert auc["Random Forest"] == pytest.approx(0.750, abs=0.005)
    assert auc["Gradient Boosted Trees"] == pytest.approx(0.744, abs=0.005)
    assert auc["Neural Network"] == pytest.approx(0.743, abs=0.005)
    assert r["neural_network_ranking"][0]["BoughtAgainPct"] == pytest.approx(96.1, abs=1)
