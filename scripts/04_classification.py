"""Problem 1: klasyfikacja typu klienta (casual vs member) - regresja logistyczna vs las losowy."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pyspark import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import functions as F

from spark_app.common import (CLEAN_PATH, CONFIG, ML_DIR, MODELS_DIR, SEED, get_spark, output_dir, save_json,
                              save_run_info)

CATEGORICAL = ["rideable_type", "day_of_week", "month_str"]
NUMERIC = ["log_duration", "log_distance", "speed_kmh", "hour_sin", "hour_cos", "round_trip",
           "start_lat", "start_lng", "end_lat", "end_lng"]


def prepare(df):
    return (
        df.withColumn("label", F.col("is_casual").cast("double"))
        # czas i dystans mają silnie prawostronnie skośne rozkłady
        .withColumn("log_duration", F.log1p("duration_min"))
        .withColumn("log_distance", F.log1p("distance_km"))
        .withColumn("speed_kmh", F.col("distance_km") / (F.col("duration_min") / 60))
        # godzina jest cykliczna: 23 i 0 powinny być blisko siebie
        .withColumn("hour_sin", F.sin(2 * math.pi * F.col("hour") / 24))
        .withColumn("hour_cos", F.cos(2 * math.pi * F.col("hour") / 24))
        .withColumn("month_str", F.col("month").cast("string"))
        .select("label", *CATEGORICAL, *NUMERIC)
    )


def build_models(cfg):
    indexers = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep") for c in CATEGORICAL]
    indexed = [f"{c}_idx" for c in CATEGORICAL]

    lr = LogisticRegression(featuresCol="features", labelCol="label", weightCol="weight", maxIter=100)
    lr_pipeline = Pipeline(stages=indexers + [
        OneHotEncoder(inputCols=indexed, outputCols=[f"{c}_ohe" for c in CATEGORICAL]),
        VectorAssembler(inputCols=NUMERIC + [f"{c}_ohe" for c in CATEGORICAL], outputCol="features_raw"),
        StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True),
        lr,
    ])
    lr_grid = (ParamGridBuilder()
               .addGrid(lr.regParam, cfg["logistic_regression_grid"]["regParam"])
               .addGrid(lr.elasticNetParam, cfg["logistic_regression_grid"]["elasticNetParam"])
               .build())

    # drzewa nie wymagają one-hot ani skalowania; indeksy kategorii mają metadane nominalne
    rf = RandomForestClassifier(featuresCol="features", labelCol="label", weightCol="weight", seed=SEED)
    rf_pipeline = Pipeline(stages=indexers + [
        VectorAssembler(inputCols=NUMERIC + indexed, outputCol="features"),
        rf,
    ])
    rf_grid = (ParamGridBuilder()
               .addGrid(rf.numTrees, cfg["random_forest_grid"]["numTrees"])
               .addGrid(rf.maxDepth, cfg["random_forest_grid"]["maxDepth"])
               .build())

    return {
        "logistic_regression": (lr_pipeline, lr_grid, "features_raw"),
        "random_forest": (rf_pipeline, rf_grid, "features"),
    }


def feature_names(df, column: str) -> list[str]:
    attrs = df.schema[column].metadata["ml_attr"]["attrs"]
    return [name for _, name in sorted((a["idx"], a["name"]) for group in attrs.values() for a in group)]


def evaluate(predictions) -> dict:
    binary = BinaryClassificationEvaluator(labelCol="label")
    multi = MulticlassClassificationEvaluator(labelCol="label")
    cm = {(int(r["label"]), int(r["prediction"])): r["count"]
          for r in predictions.groupBy("label", "prediction").count().collect()}
    tp, fp, fn, tn = cm.get((1, 1), 0), cm.get((0, 1), 0), cm.get((1, 0), 0), cm.get((0, 0), 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "auc_roc": binary.setMetricName("areaUnderROC").evaluate(predictions),
        "auc_pr": binary.setMetricName("areaUnderPR").evaluate(predictions),
        "accuracy": multi.setMetricName("accuracy").evaluate(predictions),
        "f1_weighted": multi.setMetricName("f1").evaluate(predictions),
        "casual_precision": precision,
        "casual_recall": recall,
        "casual_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def roc_points(predictions) -> pd.DataFrame:
    """Krzywa ROC z prawdopodobieństw zgrupowanych w 100 koszykach (mała tabela do wykresu)."""
    pdf = (predictions.withColumn("p", F.round(vector_to_array("probability")[1], 2))
           .groupBy("p", "label").count().toPandas()
           .pivot(index="p", columns="label", values="count").fillna(0).sort_index(ascending=False))
    return pd.DataFrame({"fpr": pdf[0.0].cumsum() / pdf[0.0].sum(), "tpr": pdf[1.0].cumsum() / pdf[1.0].sum()})


def main() -> None:
    spark = get_spark("citibike-classification")
    cfg = CONFIG["classification"]
    out = output_dir("classification")
    fig = out / "figures"

    data = prepare(spark.read.parquet(str(CLEAN_PATH)).sample(fraction=cfg["sample_fraction"], seed=SEED))
    train, test = data.randomSplit([1 - cfg["test_fraction"], cfg["test_fraction"]], seed=SEED)

    # wagi klas wyznaczane wyłącznie na zbiorze treningowym (zbiór testowy nie bierze udziału w uczeniu)
    counts = {int(r["label"]): r["count"] for r in train.groupBy("label").count().collect()}
    n_train = sum(counts.values())
    weights = {label: n_train / (2 * count) for label, count in counts.items()}
    train = train.withColumn("weight", F.when(F.col("label") == 1, weights[1]).otherwise(weights[0]))

    # zbiór treningowy jest wielokrotnie czytany przez walidację krzyżową, testowy przez oba modele
    train.persist(StorageLevel.MEMORY_AND_DISK)
    test.persist(StorageLevel.MEMORY_AND_DISK)
    n_test = test.count()
    test.write.mode("overwrite").parquet(str(ML_DIR / "classification_test.parquet"))

    majority_share = test.filter(F.col("label") == 0).count() / n_test
    results, cv_rows, rocs = {}, [], {}
    evaluator = BinaryClassificationEvaluator(labelCol="label", metricName=cfg["selection_metric"])

    for name, (pipeline, grid, names_column) in build_models(cfg).items():
        print(f"Walidacja krzyżowa: {name} ({len(grid)} konfiguracji x {cfg['cv_folds']} foldy)")
        cv = CrossValidator(estimator=pipeline, estimatorParamMaps=grid, evaluator=evaluator,
                            numFolds=cfg["cv_folds"], seed=SEED, parallelism=2)
        cv_model = cv.fit(train)

        for params, metric in zip(grid, cv_model.avgMetrics):
            cv_rows.append({"model": name, **{p.name: v for p, v in params.items()}, "cv_auc_roc": round(metric, 5)})
        best_index = max(range(len(grid)), key=lambda i: cv_model.avgMetrics[i])
        best = cv_model.bestModel
        best.write().overwrite().save(str(MODELS_DIR / "classification" / name))

        predictions = best.transform(test)
        metrics = evaluate(predictions)
        rocs[name] = roc_points(predictions)

        stage = best.stages[-1]
        names = feature_names(predictions, names_column)
        if name == "logistic_regression":
            weights_series = pd.Series(stage.coefficients.toArray(), index=names)
        else:
            weights_series = pd.Series(stage.featureImportances.toArray(), index=names)
        weights_series.sort_values(key=abs, ascending=False).rename("value").to_csv(out / f"features_{name}.csv")

        results[name] = {
            "best_params": {p.name: v for p, v in grid[best_index].items()},
            "cv_best_auc_roc": cv_model.avgMetrics[best_index],
            "test": metrics,
        }
        print(f"  najlepsze parametry: {results[name]['best_params']}, AUC test: {metrics['auc_roc']:.4f}")

    # model końcowy wybierany na podstawie walidacji krzyżowej, a nie wyniku na teście
    final = max(results, key=lambda n: results[n]["cv_best_auc_roc"])
    pd.DataFrame(cv_rows).to_csv(out / "cv_results.csv", index=False)
    save_json(out / "metrics.json", {
        "problem": "klasyfikacja binarna: casual (1) vs member (0)",
        "split": {"sample_fraction": cfg["sample_fraction"], "test_fraction": cfg["test_fraction"],
                  "seed": SEED, "train_rows": n_train, "test_rows": n_test, "cv_folds": cfg["cv_folds"]},
        "class_weights_from_train": weights,
        "baseline_majority_accuracy": majority_share,
        "models": results,
        "final_model": final,
    })

    comparison = pd.DataFrame({n: {k: v for k, v in r["test"].items() if k != "confusion_matrix"}
                               for n, r in results.items()})
    comparison.to_csv(out / "test_comparison.csv")
    comparison.plot(kind="bar", figsize=(9, 4), ylim=(0, 1), title="Porównanie modeli na zbiorze testowym")
    plt.tight_layout()
    plt.savefig(fig / "test_comparison.png", dpi=120)
    plt.close()

    plt.figure(figsize=(5, 5))
    for name, roc in rocs.items():
        plt.plot(roc["fpr"], roc["tpr"], label=f"{name} (AUC={results[name]['test']['auc_roc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("Krzywe ROC (zbiór testowy)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig / "roc_curves.png", dpi=120)
    plt.close()

    importances = pd.read_csv(out / "features_random_forest.csv", index_col=0)["value"].head(12)
    importances.sort_values().plot(kind="barh", figsize=(7, 5), title="Ważność cech - las losowy")
    plt.tight_layout()
    plt.savefig(fig / "rf_feature_importance.png", dpi=120)
    plt.close()

    train.unpersist()
    test.unpersist()
    save_run_info("04_classification", spark, {"final_model": final})
    print(comparison.round(4).to_string())
    print(f"Model końcowy (najlepszy w walidacji krzyżowej): {final}")
    spark.stop()


if __name__ == "__main__":
    main()
