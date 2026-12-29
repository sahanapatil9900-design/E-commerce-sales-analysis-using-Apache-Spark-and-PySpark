"""
E-Commerce Sales Analysis Using Apache Spark and PySpark

    python main.py                run the whole project
    python main.py clean          run one step (see STEPS below)
    python main.py clean sales    run several steps in the given order
"""
import argparse
import time

from src import (charts, customer_segmentation, data_cleaning, download, hive_warehouse,
                 market_basket, repeat_purchase, sales_analytics)
from src.spark_session import get_spark


def spark_step(function, **session):
    def step():
        spark = get_spark(**session)
        try:
            function(spark)
        finally:
            spark.stop()
    return step


def benchmark():
    from src import benchmark as speed_test
    speed_test.run()


STEPS = {
    "download": (download.run, "download the dataset"),
    "clean": (spark_step(data_cleaning.run), "audit and clean the raw data"),
    "hive": (spark_step(hive_warehouse.run, hive=True), "load the clean data into a Hive table"),
    "sales": (spark_step(sales_analytics.run), "sales by month, hour, country and product"),
    "segments": (spark_step(customer_segmentation.run), "customer segments with K-Means"),
    "basket": (spark_step(market_basket.run), "products bought together with FP-Growth"),
    "predict": (spark_step(repeat_purchase.run), "neural network for repeat purchase"),
    "charts": (charts.run, "draw the charts"),
    "experiments": (spark_step(repeat_purchase.run_experiments),
                    "optional: training length and network depth"),
    "benchmark": (benchmark, "optional: speed test up to 20.8 million rows"),
}
OPTIONAL = ("experiments", "benchmark")


def main():
    parser = argparse.ArgumentParser(
        description="E-Commerce Sales Analysis Using Apache Spark and PySpark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="steps:\n" + "\n".join(f"  {n:<12} {text}" for n, (_, text) in STEPS.items()))
    parser.add_argument("steps", nargs="*", metavar="step",
                        help="steps to run; leave empty to run all except the optional ones")
    chosen = parser.parse_args().steps or [s for s in STEPS if s not in OPTIONAL]
    unknown = [s for s in chosen if s not in STEPS]
    if unknown:
        parser.error(f"unknown step: {', '.join(unknown)} (choose from {', '.join(STEPS)})")

    for name in chosen:
        print(f"\n===== {name}: {STEPS[name][1]} =====")
        began = time.time()
        STEPS[name][0]()
        print(f"===== {name} finished in {time.time() - began:.0f} s =====")


if __name__ == "__main__":
    main()
