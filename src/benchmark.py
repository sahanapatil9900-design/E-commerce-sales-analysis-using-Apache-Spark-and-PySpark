"""Speed test: one core against two cores as the data grows to 20.8 million rows.

The larger inputs are the real clean dataset repeated 10, 20 and 40 times. Timings depend on
the computer, so yours will differ from the ones in the report.
"""
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from pyspark.sql import functions as F

from src import config
from src.results import Results
from src.spark_session import get_spark

COPIES = (1, 10, 20, 40)
RUNS = 5


def make_input(spark, base, copies):
    path = config.BENCHMARK_DATA / f"parquet_{copies}x"
    if not (path / "_SUCCESS").exists():
        big = base.crossJoin(spark.range(copies).drop("id"))
        big.repartition(8).write.mode("overwrite").parquet(str(path))
    return path


def query(spark, path):
    """Total sales, orders and customers by month and country. noop runs it without saving."""
    (spark.read.parquet(str(path)).groupBy("Month", "Country")
     .agg(F.sum("Revenue"), F.countDistinct("InvoiceNo"), F.countDistinct("CustomerID"))
     .write.format("noop").mode("overwrite").save())


def median_seconds(spark, path):
    query(spark, path)                               # warm-up, not timed
    times = []
    for _ in range(RUNS):
        start = time.perf_counter()
        query(spark, path)
        times.append(time.perf_counter() - start)
    return round(statistics.median(times), 2)


def measure(cores):
    spark = get_spark("Benchmark", cores=cores)
    base = spark.read.parquet(str(config.CLEAN_SALES))
    n = base.count()
    rows = []
    for copies in COPIES:
        seconds = median_seconds(spark, make_input(spark, base, copies))
        rows.append({"cores": cores, "rows": n * copies, "seconds": seconds,
                     "million_rows_per_second": round(n * copies / seconds / 1e6, 2)})
        print(rows[-1], flush=True)
    spark.stop()
    return rows


def run():
    results = Results("benchmark")
    timings = []
    for cores in (2, 1):
        # A new process gives each setting a fresh Java engine, so neither starts warmed up.
        with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
            timings += pool.submit(measure, cores).result()
    results.put("timings", timings)
    return results.save()
