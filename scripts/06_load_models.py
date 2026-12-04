"""Ponowne wczytanie zapisanych modeli i sprawdzenie, że dają te same wyniki co przy treningu."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator, ClusteringEvaluator

from spark_app.common import ML_DIR, MODELS_DIR, OUTPUTS_DIR, get_spark


def main() -> None:
    spark = get_spark("citibike-load-models")

    saved = json.loads((OUTPUTS_DIR / "classification" / "metrics.json").read_text(encoding="utf-8"))
    test = spark.read.parquet(str(ML_DIR / "classification_test.parquet"))
    evaluator = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
    for name in saved["models"]:
        model = PipelineModel.load(str(MODELS_DIR / "classification" / name))
        auc = evaluator.evaluate(model.transform(test))
        print(f"{name}: AUC po wczytaniu = {auc:.4f}, zapisane = {saved['models'][name]['test']['auc_roc']:.4f}")

    saved = json.loads((OUTPUTS_DIR / "clustering" / "metrics.json").read_text(encoding="utf-8"))
    stations = spark.read.parquet(str(ML_DIR / "station_features.parquet"))
    evaluator = ClusteringEvaluator(featuresCol="features", metricName="silhouette")
    for name, info in saved["best"].items():
        model = PipelineModel.load(str(MODELS_DIR / "clustering" / name))
        silhouette = evaluator.evaluate(model.transform(stations))
        print(f"{name}: silhouette po wczytaniu = {silhouette:.4f}, zapisane = {info['silhouette']:.4f}")

    spark.stop()


if __name__ == "__main__":
    main()
