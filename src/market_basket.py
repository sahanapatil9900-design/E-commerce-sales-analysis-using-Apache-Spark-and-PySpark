"""Phase 4, part 3: find products that are bought together, using FP-Growth."""
from pyspark.ml.fpm import FPGrowth
from pyspark.sql import functions as F

from src import config
from src.data_cleaning import load_clean_sales
from src.results import Results


def build_baskets(sales, country="United Kingdom"):
    """One row per order, holding its list of different products (at least two)."""
    return (sales.filter(F.col("Country") == country)
            .groupBy("InvoiceNo").agg(F.sort_array(F.collect_set("Product")).alias("items"))
            .filter(F.size("items") >= 2).cache())


def find_rules(baskets, support=config.MIN_SUPPORT, confidence=config.MIN_CONFIDENCE):
    return FPGrowth(itemsCol="items", minSupport=support, minConfidence=confidence).fit(baskets)


def readable(rules):
    """Support: share of orders with both sides. Confidence: share of orders with the left side
    that also have the right side. Lift: how many times more often than in general."""
    return (rules.select(
                F.concat_ws(" + ", "antecedent").alias("IfBought"),
                F.concat_ws(" + ", "consequent").alias("AlsoBuys"),
                F.round(100 * F.col("support"), 2).alias("SupportPct"),
                F.round(100 * F.col("confidence"), 1).alias("ConfidencePct"),
                F.round("lift", 1).alias("Lift"))
            .orderBy(F.desc("Lift"), F.desc("ConfidencePct")))


def run(spark):
    results = Results("market_basket")
    baskets = build_baskets(load_clean_sales(spark))
    results.put("baskets", baskets.count())
    model = find_rules(baskets)
    results.put("frequent_itemsets", model.freqItemsets.count())
    results.put("rules", model.associationRules.count())
    results.table(readable(model.associationRules), "product_rules")
    return results.save()
