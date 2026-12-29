"""Sales analytics, customer segments and product rules on small data."""
import pytest

from src.customer_segmentation import name_segments, rfm_table
from src.data_cleaning import clean
from src.market_basket import build_baskets, find_rules, readable
from src.sales_analytics import QUERIES, monthly_retention, revenue_share_of_top


@pytest.fixture(scope="module")
def sales(make_raw):
    data = clean(make_raw([
        ("1", "20001", "MUG", 10, "1/3/2011 10:00", 10.0, "C1"),            # 100, January
        ("2", "20001", "MUG", 5, "2/3/2011 10:00", 10.0, "C1"),             #  50, February
        ("3", "20002", "PLATE", 10, "2/4/2011 11:00", 10.0, "C2", "France"),  # 100, February
        ("4", "20002", "PLATE", 5, "3/7/2011 12:00", 10.0, None),           #  50, March, guest
    ])).sales.cache()
    data.createOrReplaceTempView("sales")
    return data


def test_monthly_growth(spark, sales):
    rows = spark.sql(QUERIES["monthly_sales"]).collect()
    assert [(r.Month, r.Revenue, r.GrowthPct) for r in rows] == [
        ("2011-01", 100.0, None), ("2011-02", 150.0, 50.0), ("2011-03", 50.0, -66.7)]


def test_country_shares_add_up_to_100(spark, sales):
    rows = {r.Country: r.SharePct for r in spark.sql(QUERIES["sales_by_country"]).collect()}
    assert rows == {"United Kingdom": 66.67, "France": 33.33}


def test_revenue_share_of_all_products_is_100(sales):
    assert revenue_share_of_top(sales, "StockCode", percents=(100,)) == {"top_100_pct": 100.0}


def test_retention_counts_customers_who_come_back(sales):
    rows = {(r.FirstOrderMonth, r.MonthsLater): r.RetentionPct
            for r in monthly_retention(sales).collect()}
    assert rows == {("2011-01", 0): 100.0, ("2011-01", 1): 100.0, ("2011-02", 0): 100.0}


def test_rfm_values(sales):
    rows = {r.CustomerID: (r.Recency, r.Frequency, r.Monetary) for r in rfm_table(sales).collect()}
    assert rows == {"C1": (2, 2, 150.0), "C2": (1, 1, 100.0)}       # guests are left out


def test_segment_names(spark):
    profile = spark.createDataFrame(
        [(0, 20.0, 400.0), (1, 186.0, 300.0), (2, 52.0, 1300.0), (3, 9.0, 3600.0)],
        ["prediction", "MedianRecency", "MedianSpend"])
    names = {r.prediction: r.Segment for r in name_segments(profile).collect()}
    assert names == {3: "Champions", 2: "Loyal", 0: "New or light", 1: "Dormant"}


def test_products_bought_together_become_a_rule(make_raw):
    rows = []
    for i in range(10):
        rows.append((str(i), "20001", "CUP", 1, "3/1/2011 10:00", 1.0, "C1"))
        rows.append((str(i), "20002" if i < 8 else "20003", "SAUCER" if i < 8 else "BOWL",
                     1, "3/1/2011 10:00", 1.0, "C1"))
    rules = readable(find_rules(build_baskets(clean(make_raw(rows)).sales)).associationRules)
    found = {(r.IfBought, r.AlsoBuys): (r.SupportPct, r.ConfidencePct) for r in rules.collect()}
    assert found[("CUP", "SAUCER")] == (80.0, 80.0)
    assert found[("SAUCER", "CUP")] == (80.0, 100.0)
