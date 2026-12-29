"""Phase 3: load the clean sales into a Hive table (ORC, partitioned by month) and query it.

The Hive metastore is the one bundled with PySpark, so Hive needs no separate installation.
"""
import os

from pyspark.sql import functions as F

from src import config
from src.results import Results

CREATE_TABLE = """
    CREATE TABLE IF NOT EXISTS ecommerce.sales (
        InvoiceNo STRING, StockCode STRING, Product STRING, Quantity INT, UnitPrice DOUBLE,
        Revenue DOUBLE, InvoiceTS TIMESTAMP, CustomerID STRING, Country STRING)
    PARTITIONED BY (Month STRING)
    STORED AS ORC"""

LOAD_TABLE = """
    INSERT OVERWRITE TABLE ecommerce.sales PARTITION (Month)
    SELECT InvoiceNo, StockCode, Product, Quantity, UnitPrice, Revenue, InvoiceTS,
           CustomerID, Country, Month
    FROM staging DISTRIBUTE BY Month"""

TOP_COUNTRIES = """
    SELECT Country, ROUND(SUM(Revenue), 2) AS Revenue
    FROM ecommerce.sales GROUP BY Country ORDER BY Revenue DESC LIMIT 5"""


def data_files(folder):
    return [os.path.join(d, f) for d, _, files in os.walk(folder) for f in files
            if not f.startswith((".", "_"))]


def size_mb(files):
    return round(sum(map(os.path.getsize, files)) / 1e6, 1)


def run(spark):
    """`spark` must be a session created with get_spark(hive=True)."""
    results = Results("hive_warehouse")
    spark.read.parquet(str(config.CLEAN_SALES)).createOrReplaceTempView("staging")
    spark.sql("CREATE DATABASE IF NOT EXISTS ecommerce")
    spark.sql(CREATE_TABLE)
    spark.sql(LOAD_TABLE)

    rows, revenue = spark.sql(
        "SELECT COUNT(*), ROUND(SUM(Revenue), 2) FROM ecommerce.sales").first()
    results.put("rows", rows)
    results.put("revenue", revenue)
    results.put("partitions", spark.sql("SHOW PARTITIONS ecommerce.sales").count())
    results.table(spark.sql(TOP_COUNTRIES), "hive_top_countries")

    # Partition pruning: a query on one month should open only that month's file.
    files = data_files(config.HIVE_WAREHOUSE / "ecommerce.db" / "sales")
    november = spark.sql("SELECT * FROM ecommerce.sales WHERE Month = '2011-11'")
    results.put("data_files", len(files))
    results.put("files_read_for_one_month",
                november.select(F.input_file_name()).distinct().count())
    results.put("size_mb", {"raw_csv": size_mb([config.RAW_CSV]),
                            "clean_parquet": size_mb(data_files(config.CLEAN_SALES)),
                            "hive_orc": size_mb(files)})
    return results.save()
