"""Phase 4, part 1: sales by month, weekday, hour, country and product, using Spark SQL."""
from pyspark.sql import Window
from pyspark.sql import functions as F

from src.data_cleaning import load_clean_sales
from src.results import Results

KPI = """
    SELECT COUNT(*) AS lines, COUNT(DISTINCT InvoiceNo) AS orders,
           COUNT(DISTINCT CustomerID) AS customers, COUNT(DISTINCT StockCode) AS products,
           COUNT(DISTINCT Country) AS countries, SUM(Quantity) AS units,
           ROUND(SUM(Revenue), 2) AS revenue,
           ROUND(SUM(Revenue) / COUNT(DISTINCT InvoiceNo), 2) AS average_order,
           ROUND(SUM(CASE WHEN CustomerID IS NULL THEN Revenue END), 2) AS guest_revenue
    FROM sales"""

QUERIES = {
    "monthly_sales": """
        WITH m AS (SELECT Month, ROUND(SUM(Revenue), 2) AS Revenue,
                          COUNT(DISTINCT InvoiceNo) AS Orders,
                          COUNT(DISTINCT CustomerID) AS Customers,
                          COUNT(DISTINCT TO_DATE(InvoiceTS)) AS TradingDays
                   FROM sales GROUP BY Month)
        SELECT *, ROUND(Revenue / Orders, 2) AS AverageOrder,
               ROUND(100 * (Revenue / LAG(Revenue) OVER (ORDER BY Month) - 1), 1) AS GrowthPct
        FROM m ORDER BY Month""",
    "sales_by_weekday": """
        SELECT Weekday, ROUND(SUM(Revenue), 2) AS Revenue, COUNT(DISTINCT InvoiceNo) AS Orders
        FROM sales GROUP BY Weekday ORDER BY Revenue DESC""",
    "sales_by_hour": """
        SELECT Hour, ROUND(SUM(Revenue), 2) AS Revenue, COUNT(DISTINCT InvoiceNo) AS Orders
        FROM sales GROUP BY Hour ORDER BY Hour""",
    "sales_by_weekday_and_hour": """
        SELECT Weekday, Hour, ROUND(SUM(Revenue), 2) AS Revenue
        FROM sales GROUP BY Weekday, Hour ORDER BY Weekday, Hour""",
    "sales_by_country": """
        SELECT Country, ROUND(SUM(Revenue), 2) AS Revenue,
               COUNT(DISTINCT InvoiceNo) AS Orders, COUNT(DISTINCT CustomerID) AS Customers,
               ROUND(SUM(Revenue) / COUNT(DISTINCT InvoiceNo), 2) AS AverageOrder,
               ROUND(100 * SUM(Revenue) / SUM(SUM(Revenue)) OVER (), 2) AS SharePct
        FROM sales GROUP BY Country ORDER BY Revenue DESC""",
    "top_products": """
        SELECT StockCode, Product, ROUND(SUM(Revenue), 2) AS Revenue, SUM(Quantity) AS Units,
               COUNT(DISTINCT InvoiceNo) AS Orders
        FROM sales GROUP BY StockCode, Product ORDER BY Revenue DESC LIMIT 10""",
}


def revenue_share_of_top(sales, column, percents=(1, 5, 10, 20, 50)):
    """What share of revenue comes from the top x percent of products or customers?"""
    totals = (sales.filter(F.col(column).isNotNull())
              .groupBy(column).agg(F.sum("Revenue").alias("v"))
              .withColumn("rank", F.percent_rank().over(Window.orderBy(F.desc("v")))).cache())
    overall = totals.agg(F.sum("v")).first()[0]
    return {f"top_{p}_pct": round(100 * totals.filter(F.col("rank") <= p / 100)
                                  .agg(F.sum("v")).first()[0] / overall, 1) for p in percents}


def monthly_retention(sales):
    """Share of each month's new customers who ordered again in the following months."""
    known = sales.filter(F.col("CustomerID").isNotNull())
    first = known.groupBy("CustomerID").agg(F.trunc(F.min("InvoiceTS"), "month").alias("Start"))
    active = (known.join(first, "CustomerID")
              .withColumn("MonthsLater",
                          F.months_between(F.trunc("InvoiceTS", "month"), "Start").cast("int"))
              .groupBy(F.date_format("Start", "yyyy-MM").alias("FirstOrderMonth"), "MonthsLater")
              .agg(F.countDistinct("CustomerID").alias("Active")))
    size = F.first("Active").over(Window.partitionBy("FirstOrderMonth").orderBy("MonthsLater"))
    return (active.withColumn("NewCustomers", size)
            .withColumn("RetentionPct", F.round(100 * F.col("Active") / F.col("NewCustomers"), 1))
            .orderBy("FirstOrderMonth", "MonthsLater"))


def run(spark):
    results = Results("sales_analytics")
    sales = load_clean_sales(spark)
    sales.createOrReplaceTempView("sales")

    results.put("kpi", spark.sql(KPI).first().asDict())
    results.put("median_order", round(
        sales.groupBy("InvoiceNo").agg(F.sum("Revenue").alias("v"))
        .agg(F.expr("percentile(v, 0.5)")).first()[0], 2))
    for name, query in QUERIES.items():
        results.table(spark.sql(query), name)
    results.table(monthly_retention(sales), "customer_retention")
    results.put("product_concentration", revenue_share_of_top(sales, "StockCode"))
    results.put("customer_concentration", revenue_share_of_top(sales, "CustomerID"))
    return results.save()
