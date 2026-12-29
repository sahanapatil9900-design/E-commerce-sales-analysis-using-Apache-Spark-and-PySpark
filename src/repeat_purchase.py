"""Phase 5: a neural network that predicts whether a customer will order again in 90 days.

The timeline is cut 90 days before the last order. Features use only what was known at the
cut-off, and the label uses only the 90 days after it, so the model never sees the future.
"""
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import (GBTClassifier, LogisticRegression,
                                       MultilayerPerceptronClassifier,
                                       RandomForestClassifier)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import Window
from pyspark.sql import functions as F

from src import config
from src.data_cleaning import clean, load_raw
from src.results import Results

FEATURES = ["Recency", "Frequency", "Monetary", "Tenure", "AvgOrderValue", "AvgBasketLines",
            "DistinctProducts", "ActiveMonths", "Orders90d", "Revenue90d", "AvgGapDays",
            "Cancels", "IsUK"]
LAYERS = [len(FEATURES), *config.HIDDEN_LAYERS, 2]
BASELINE = "Always predict will buy (baseline)"
NETWORK = "Neural Network"


# ------------------------------------------------------------------ data
def build_dataset(spark, data):
    """One row per customer: 13 features, the label and a fold number. Also returns the cut-off."""
    known = data.lines.filter(F.col("CustomerID").isNotNull())
    real = known.filter(~F.col("Reversed"))
    last_day = real.agg(F.max(F.to_date("InvoiceTS"))).first()[0]
    cutoff = spark.range(1).select(
        F.date_sub(F.lit(last_day), config.PREDICTION_DAYS)).first()[0]
    day = F.to_date("InvoiceTS")

    # On the cut-off day, a sale cancelled later still looked like a real sale.
    reversal_known = F.coalesce(F.col("Reversed") & (F.to_date("CancelTS") <= F.lit(cutoff)),
                                F.lit(False))
    past = known.filter(~reversal_known & (day <= F.lit(cutoff)))
    buyers = (real.filter(day > F.lit(cutoff)).select("CustomerID").distinct()
              .withColumn("label", F.lit(1.0)))
    cancels = (data.cancellations.filter(day <= F.lit(cutoff))
               .groupBy("CustomerID").agg(F.countDistinct("InvoiceNo").alias("Cancels")))

    days_ago = F.datediff(F.lit(cutoff), "InvoiceTS")
    recent = days_ago < 90
    table = (past.groupBy("CustomerID").agg(
                 F.min(days_ago).alias("Recency"),
                 F.countDistinct("InvoiceNo").alias("Frequency"),
                 F.sum("Revenue").alias("Monetary"),
                 F.max(days_ago).alias("Tenure"),
                 F.count("*").alias("Lines"),
                 F.countDistinct("StockCode").alias("DistinctProducts"),
                 F.countDistinct("Month").alias("ActiveMonths"),
                 F.countDistinct(F.when(recent, F.col("InvoiceNo"))).alias("Orders90d"),
                 F.sum(F.when(recent, F.col("Revenue")).otherwise(0.0)).alias("Revenue90d"),
                 F.max((F.col("Country") == "United Kingdom").cast("int")).alias("IsUK"))
             .withColumn("AvgOrderValue", F.col("Monetary") / F.col("Frequency"))
             .withColumn("AvgBasketLines", F.col("Lines") / F.col("Frequency"))
             .withColumn("AvgGapDays",
                         F.when(F.col("Frequency") > 1,
                                (F.col("Tenure") - F.col("Recency")) / (F.col("Frequency") - 1))
                         .otherwise(F.col("Tenure")))
             .join(cancels, "CustomerID", "left").join(buyers, "CustomerID", "left")
             .fillna(0, ["Cancels", "label"]))
    for name in FEATURES[:-1]:                 # log scale tames the long right tails
        table = table.withColumn(name, F.log1p(F.col(name).cast("double")))
    dataset = (table.select("CustomerID", "label", *FEATURES).orderBy("CustomerID").coalesce(1)
               .withColumn("fold", F.floor(F.rand(config.SEED) * config.N_FOLDS).cast("int"))
               .cache())
    return dataset, cutoff


# ---------------------------------------------------------------- models
def neural_network(layers=None, iterations=config.MLP_ITERATIONS):
    return MultilayerPerceptronClassifier(layers=layers or LAYERS, maxIter=iterations,
                                          blockSize=128, seed=config.SEED)


def models():
    return {
        BASELINE: None,
        "Logistic Regression": LogisticRegression(maxIter=100, regParam=0.01),
        "Random Forest": RandomForestClassifier(numTrees=200, maxDepth=7, seed=config.SEED),
        "Gradient Boosted Trees": GBTClassifier(maxIter=40, maxDepth=3, stepSize=0.1,
                                                seed=config.SEED),
        NETWORK: neural_network(),
    }


def with_scaling(estimator):
    return Pipeline(stages=[VectorAssembler(inputCols=FEATURES, outputCol="v"),
                            StandardScaler(inputCol="v", outputCol="features", withMean=True),
                            estimator])


def weight_count(layers):
    return sum((a + 1) * b for a, b in zip(layers, layers[1:]))


# ------------------------------------------------------------ evaluation
def auc(predictions):
    """ROC-AUC from the "probability" column. The network's "rawPrediction" holds two separate
    outputs and the evaluator reads only the second, which would rank customers wrongly."""
    return BinaryClassificationEvaluator(rawPredictionCol="probability").evaluate(predictions)


def confusion_scores(predictions):
    def cell(label, prediction):
        return F.sum(((F.col("label") == label) & (F.col("prediction") == prediction)).cast("int"))

    tp, fp, fn, tn = predictions.agg(cell(1, 1), cell(0, 1), cell(1, 0), cell(0, 0)).first()
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"accuracy": (tp + tn) / (tp + fp + fn + tn), "precision": precision,
            "recall": recall, "f1": 2 * precision * recall / max(precision + recall, 1e-9)}


def split(dataset, fold):
    return dataset.filter(F.col("fold") != fold), dataset.filter(F.col("fold") == fold)


def cross_validate(dataset, estimator):
    """Average scores over the folds, plus every customer's score from the fold it was held out."""
    scores, held_out = [], None
    for fold in range(config.N_FOLDS):
        train, test = split(dataset, fold)
        if estimator is None:
            s = {**confusion_scores(test.withColumn("prediction", F.lit(1.0))), "auc": 0.5}
        else:
            predictions = with_scaling(estimator).fit(train).transform(test).cache()
            s = {**confusion_scores(predictions), "auc": auc(predictions)}
            part = predictions.select("CustomerID", "label",
                                      vector_to_array("probability")[1].alias("score"))
            held_out = part if held_out is None else held_out.union(part)
        scores.append(s)
    mean = {m: sum(s[m] for s in scores) / len(scores) for m in scores[0]}
    spread = (sum((s["auc"] - mean["auc"]) ** 2 for s in scores) / (len(scores) - 1)) ** 0.5
    return {**{m: round(v, 4) for m, v in mean.items()}, "auc_sd": round(spread, 4)}, held_out


def ranking_test(held_out):
    """Sort customers by score into ten equal groups. How many in each really bought again?"""
    order = Window.orderBy(F.desc("score"), "CustomerID")
    return (held_out.withColumn("Group", F.ntile(10).over(order))
            .groupBy("Group").agg(F.count("*").alias("Customers"),
                                  F.sum("label").cast("int").alias("BoughtAgain"),
                                  F.round(100 * F.avg("label"), 1).alias("BoughtAgainPct"))
            .orderBy("Group"))


def feature_importance(dataset):
    forest = with_scaling(models()["Random Forest"]).fit(dataset).stages[-1]
    pairs = zip(FEATURES, forest.featureImportances.toArray())
    return dict(sorted(((f, round(float(v), 4)) for f, v in pairs), key=lambda p: -p[1]))


# ----------------------------------------------------------------- steps
def run(spark):
    results = Results("repeat_purchase")
    dataset, cutoff = build_dataset(spark, clean(load_raw(spark)))
    results.put("dataset", {"cutoff": str(cutoff), "customers": dataset.count(),
                            "bought_again": dataset.filter("label = 1").count(),
                            "features": len(FEATURES), "layers": LAYERS,
                            "weights": weight_count(LAYERS)})
    comparison = []
    for name, estimator in models().items():
        scores, held_out = cross_validate(dataset, estimator)
        comparison.append({"model": name, **scores})
        print(comparison[-1])
        if name == NETWORK:
            results.table(ranking_test(held_out), "neural_network_ranking")
    results.table(spark.createDataFrame(comparison).select(
        "model", "accuracy", "precision", "recall", "f1", "auc", "auc_sd"), "model_comparison")
    results.put("feature_importance", feature_importance(dataset))

    final = with_scaling(neural_network()).fit(dataset)
    final.write().overwrite().save(str(config.REPEAT_MODEL))
    reloaded = PipelineModel.load(str(config.REPEAT_MODEL))
    results.put("saved_model_gives_same_predictions",
                final.transform(dataset).select("CustomerID", "prediction")
                .exceptAll(reloaded.transform(dataset).select("CustomerID", "prediction"))
                .count() == 0)
    return results.save()


def run_experiments(spark):
    """Optional: how do training time and network depth change the result?"""
    results = Results("experiments")
    dataset, _ = build_dataset(spark, clean(load_raw(spark)))

    def mean_auc(layers, iterations):
        train_auc, test_auc = [], []
        for fold in range(config.N_FOLDS):
            train, test = split(dataset, fold)
            model = with_scaling(neural_network(layers, iterations)).fit(train)
            train_auc.append(auc(model.transform(train)))
            test_auc.append(auc(model.transform(test)))
        return {"train_auc": round(sum(train_auc) / len(train_auc), 4),
                "test_auc": round(sum(test_auc) / len(test_auc), 4)}

    results.put("training_length", [{"iterations": i, **mean_auc(LAYERS, i)}
                                    for i in (10, 20, 40, 60, 100, 200, 400)])
    n = len(FEATURES)
    results.put("network_depth", [
        {"layers": "-".join(map(str, layers)), "weights": weight_count(layers),
         **mean_auc(layers, config.MLP_ITERATIONS)}
        for layers in ([n, 2], [n, 32, 2], [n, 32, 16, 2], [n, 32, 16, 8, 2])])
    return results.save()
