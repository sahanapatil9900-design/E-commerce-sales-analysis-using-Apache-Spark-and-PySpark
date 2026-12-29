"""Phase 1 and 2: load the raw CSV, audit its quality and clean it.

The important idea: a sale that was later cancelled in full is not a sale. Deleting only the
cancellation row would leave the original sale in the data, so both rows have to go.
"""
from dataclasses import dataclass

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (DoubleType, IntegerType, StringType, StructField,
                               StructType)

from src import config
from src.results import Results

SCHEMA = StructType([
    StructField("InvoiceNo", StringType()),
    StructField("StockCode", StringType()),
    StructField("Description", StringType()),
    StructField("Quantity", IntegerType()),
    StructField("InvoiceDate", StringType()),
    StructField("UnitPrice", DoubleType()),
    StructField("CustomerID", StringType()),
    StructField("Country", StringType()),
])
PRODUCT_CODE = r"^\d{5}[A-Z]*$"        # real products; excludes POST, BANK CHARGES, M, D ...
MATCH_KEY = ["CustomerID", "StockCode", "Quantity", "UnitPrice"]


@dataclass
class CleanedData:
    lines: DataFrame           # valid product sales, with a Reversed flag and CancelTS
    cancellations: DataFrame   # the cancellation rows themselves
    steps: list                # (description, rows left) after each cleaning step

    @property
    def sales(self):
        """The final clean dataset: valid sales that were not reversed later."""
        return (self.lines.filter(~F.col("Reversed"))
                .drop("rn", "CancelTS", "Reversed", "Description"))


def parse_dates(df):
    return (df.withColumn("InvoiceTS", F.to_timestamp("InvoiceDate", "M/d/yyyy H:mm"))
            .drop("InvoiceDate"))


def load_raw(spark, path=config.RAW_CSV):
    return parse_dates(spark.read.csv(str(path), header=True, schema=SCHEMA)).cache()


def is_cancellation():
    return F.col("InvoiceNo").startswith("C")


def tidy_code(df):
    return df.withColumn("StockCode", F.upper(F.trim("StockCode")))


def audit(raw):
    """Count every quality problem in the raw file."""
    def count_if(condition):
        return F.sum(condition.cast("int"))

    return raw.agg(
        F.count("*").alias("rows"),
        count_if(F.col("CustomerID").isNull()).alias("missing_customer"),
        count_if(F.col("Description").isNull()).alias("missing_description"),
        count_if(is_cancellation()).alias("cancelled_lines"),
        count_if(F.col("Quantity") <= 0).alias("non_positive_qty"),
        count_if(F.col("UnitPrice") <= 0).alias("non_positive_price"),
        count_if(F.col("InvoiceTS").isNull()).alias("bad_dates"),
        F.countDistinct("InvoiceNo").alias("invoices"),
        F.countDistinct("StockCode").alias("stock_codes"),
        F.countDistinct("CustomerID").alias("customers"),
        F.countDistinct("Country").alias("countries"),
        F.min("InvoiceTS").cast("string").alias("first_ts"),
        F.max("InvoiceTS").cast("string").alias("last_ts"),
    ).first().asDict()


def flag_reversed_sales(products, cancellations):
    """Pair each cancellation with one earlier sale of the same customer, product, quantity
    and price. row_number makes the pairing one to one when a customer repeats an order."""
    order = Window.partitionBy(*MATCH_KEY).orderBy("InvoiceTS", "InvoiceNo")
    cancelled = (tidy_code(cancellations.filter(F.col("CustomerID").isNotNull()))
                 .withColumn("Quantity", -F.col("Quantity"))
                 .withColumn("rn", F.row_number().over(order))
                 .select(*MATCH_KEY, "rn", F.col("InvoiceTS").alias("CancelTS")))
    return (products.withColumn("rn", F.row_number().over(order))
            .join(cancelled, MATCH_KEY + ["rn"], "left")
            .withColumn("Reversed", F.coalesce(F.col("CancelTS") >= F.col("InvoiceTS"),
                                               F.lit(False))))


def product_names(products):
    """One name per stock code: the description used most often."""
    rank = Window.partitionBy("StockCode").orderBy(F.desc("count"), "Product")
    return (products.filter(F.col("Description").isNotNull())
            .groupBy("StockCode", F.trim("Description").alias("Product")).count()
            .withColumn("r", F.row_number().over(rank))
            .filter("r = 1").select("StockCode", "Product"))


def clean(raw):
    unique = raw.dropDuplicates()
    cancellations = unique.filter(is_cancellation() & (F.col("Quantity") < 0))
    valid = unique.filter(~F.col("InvoiceNo").rlike("^[A-Za-z]")
                          & (F.col("Quantity") > 0) & (F.col("UnitPrice") > 0))
    products = tidy_code(valid).filter(F.col("StockCode").rlike(PRODUCT_CODE))

    lines = (flag_reversed_sales(products, cancellations)
             .withColumn("Revenue", F.round(F.col("Quantity") * F.col("UnitPrice"), 2))
             .join(F.broadcast(product_names(products)), "StockCode", "left")
             .withColumn("Month", F.date_format("InvoiceTS", "yyyy-MM"))
             .withColumn("Weekday", F.date_format("InvoiceTS", "E"))
             .withColumn("Hour", F.hour("InvoiceTS")))
    steps = [("Raw transaction lines", raw),
             ("After removing exact duplicates", unique),
             ("After removing cancellations, returns and zero prices", valid),
             ("After removing postage, fees and manual entries", products)]
    return CleanedData(lines, cancellations, steps)


def load_clean_sales(spark):
    if not config.CLEAN_SALES.exists():
        raise SystemExit("The clean dataset is missing. Run `python main.py clean` first.")
    return spark.read.parquet(str(config.CLEAN_SALES)).cache()


def run(spark):
    results = Results("cleaning")
    raw = load_raw(spark)
    results.put("audit", audit(raw))

    data = clean(raw)
    (data.sales.write.mode("overwrite").partitionBy("Month").parquet(str(config.CLEAN_SALES)))
    sales = load_clean_sales(spark)
    counts = [(text, df.count()) for text, df in data.steps]
    counts.append(("After removing fully reversed sales (final)", sales.count()))
    results.put("steps", [{"step": s, "rows": n} for s, n in counts])

    lines, revenue = data.lines.filter("Reversed").agg(F.count("*"), F.sum("Revenue")).first()
    cancelled = (tidy_code(data.cancellations).filter(F.col("StockCode").rlike(PRODUCT_CODE))
                 .agg(F.sum(-F.col("Quantity") * F.col("UnitPrice"))).first()[0])
    results.put("reversed", {"lines": lines, "revenue": round(revenue, 2),
                             "unmatched_value": round(cancelled - revenue, 2)})
    results.table(data.lines.filter("Reversed").orderBy(F.desc("Revenue"))
                  .select("InvoiceNo", "Product", "Quantity", "UnitPrice", "Revenue",
                          F.col("InvoiceTS").cast("string").alias("SaleTS"),
                          F.col("CancelTS").cast("string").alias("CancelTS")).limit(5),
                  "largest_reversed_sales")
    results.table(data.lines.groupBy("Product").agg(F.sum("Revenue").alias("Revenue"))
                  .orderBy(F.desc("Revenue")).limit(5), "top_products_before_pairing")
    return results.save()
