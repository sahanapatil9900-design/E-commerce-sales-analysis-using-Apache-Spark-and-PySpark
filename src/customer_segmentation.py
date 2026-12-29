"""Phase 4, part 2: group customers by Recency, Frequency and Monetary value with K-Means."""
from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import Window
from pyspark.sql import functions as F

from src import config
from src.data_cleaning import load_clean_sales
from src.results import Results


def rfm_table(sales):
    """One row per customer. The log columns stop a few huge wholesalers dominating K-Means."""
    known = sales.filter(F.col("CustomerID").isNotNull())
    today = known.agg(F.date_add(F.max(F.to_date("InvoiceTS")), 1)).first()[0]
    return (known.groupBy("CustomerID").agg(
                F.datediff(F.lit(today), F.max("InvoiceTS")).alias("Recency"),
                F.countDistinct("InvoiceNo").alias("Frequency"),
                F.round(F.sum("Revenue"), 2).alias("Monetary"))
            .withColumn("logR", F.log1p("Recency"))
            .withColumn("logF", F.log1p("Frequency"))
            .withColumn("logM", F.log1p("Monetary"))
            .orderBy("CustomerID").coalesce(1).cache())


def kmeans_pipeline(k):
    return Pipeline(stages=[
        VectorAssembler(inputCols=["logR", "logF", "logM"], outputCol="v"),
        StandardScaler(inputCol="v", outputCol="features", withMean=True),
        KMeans(k=k, seed=config.SEED, initSteps=5, maxIter=50)])


def compare_k(rfm, values=range(2, 9)):
    """Silhouette (higher is better) and within-cluster error for each number of clusters."""
    silhouette = ClusteringEvaluator(featuresCol="features", metricName="silhouette")
    rows = []
    for k in values:
        model = kmeans_pipeline(k).fit(rfm)
        rows.append({"k": k,
                     "error": round(model.stages[-1].summary.trainingCost, 1),
                     "silhouette": round(silhouette.evaluate(model.transform(rfm)), 4)})
    return rows


def name_segments(profile):
    """Name the four clusters from their medians: the two biggest spenders are Champions and
    Loyal; of the other two, the one that ordered recently is New or light."""
    spend = F.row_number().over(Window.orderBy(F.desc("MedianSpend")))
    ranked = profile.withColumn("s", spend)
    low = ranked.withColumn("low", F.when(F.col("s") > 2, F.col("MedianRecency")))
    return (low.withColumn("Segment",
                           F.when(F.col("s") == 1, "Champions")
                           .when(F.col("s") == 2, "Loyal")
                           .when(F.col("low") == F.min("low").over(Window.partitionBy()),
                                 "New or light")
                           .otherwise("Dormant"))
            .drop("s", "low"))


def profile_segments(assigned):
    whole = Window.partitionBy()
    profile = (assigned.groupBy("prediction").agg(
                   F.count("*").alias("Customers"),
                   F.expr("percentile(Recency, 0.5)").alias("MedianRecency"),
                   F.expr("percentile(Frequency, 0.5)").alias("MedianOrders"),
                   F.expr("percentile(Monetary, 0.5)").alias("MedianSpend"),
                   F.round(F.sum("Monetary"), 2).alias("Revenue"))
               .withColumn("CustomerPct", F.round(
                   100 * F.col("Customers") / F.sum("Customers").over(whole), 1))
               .withColumn("RevenuePct", F.round(
                   100 * F.col("Revenue") / F.sum("Revenue").over(whole), 1)))
    return (name_segments(profile)
            .select("Segment", "Customers", "CustomerPct", "MedianRecency", "MedianOrders",
                    "MedianSpend", "Revenue", "RevenuePct")
            .orderBy(F.desc("MedianSpend")))


def run(spark):
    results = Results("customer_segmentation")
    rfm = rfm_table(load_clean_sales(spark))
    results.put("customers", rfm.count())
    results.put("ordered_more_than_once_pct", round(
        100 * rfm.agg(F.avg((F.col("Frequency") > 1).cast("int"))).first()[0], 1))
    results.put("k_comparison", compare_k(rfm))

    model = kmeans_pipeline(config.N_SEGMENTS).fit(rfm)
    results.table(profile_segments(model.transform(rfm)), "customer_segments")
    model.write().overwrite().save(str(config.SEGMENT_MODEL))
    return results.save()
