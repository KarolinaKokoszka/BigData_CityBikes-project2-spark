"""Problem 2: grupowanie stacji według charakteru ruchu - KMeans vs BisectingKMeans."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pyspark import StorageLevel
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.clustering import BisectingKMeans, KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import functions as F

from spark_app.common import (CLEAN_PATH, CONFIG, ML_DIR, MODELS_DIR, SEED, get_spark, output_dir, save_json,
                              save_run_info, save_table)

FEATURES = ["log_rides", "casual_share", "electric_share", "avg_duration_min", "avg_distance_km",
            "weekend_share", "morning_peak_share", "evening_peak_share", "round_trip_share"]
ALGORITHMS = {"kmeans": KMeans, "bisecting_kmeans": BisectingKMeans}


def station_features(df, min_rides: int):
    weekday = F.col("is_weekend") == 0
    return (
        df.filter(F.col("start_station_name") != "unknown")
        .groupBy("start_station_name")
        .agg(
            F.count("*").alias("rides"),
            F.avg("start_lat").alias("lat"),
            F.avg("start_lng").alias("lng"),
            F.avg("is_casual").alias("casual_share"),
            F.avg("is_electric").alias("electric_share"),
            F.avg("duration_min").alias("avg_duration_min"),
            F.avg("distance_km").alias("avg_distance_km"),
            F.avg("is_weekend").alias("weekend_share"),
            F.avg((weekday & F.col("hour").between(7, 9)).cast("int")).alias("morning_peak_share"),
            F.avg((weekday & F.col("hour").between(16, 19)).cast("int")).alias("evening_peak_share"),
            F.avg("round_trip").alias("round_trip_share"),
        )
        # stacje z małą liczbą przejazdów mają niestabilne udziały
        .filter(F.col("rides") >= min_rides)
        .withColumn("log_rides", F.log1p("rides"))
    )


def main() -> None:
    spark = get_spark("citibike-clustering")
    cfg = CONFIG["clustering"]
    out = output_dir("clustering")
    fig = out / "figures"

    stations = station_features(spark.read.parquet(str(CLEAN_PATH)), cfg["min_station_rides"])
    stations.write.mode("overwrite").parquet(str(ML_DIR / "station_features.parquet"))
    stations = spark.read.parquet(str(ML_DIR / "station_features.parquet"))

    # KMeans liczy odległości, więc cechy o różnych skalach (minuty, km, udziały) trzeba ustandaryzować
    prep = Pipeline(stages=[
        VectorAssembler(inputCols=FEATURES, outputCol="raw_features"),
        StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True),
    ]).fit(stations)
    scaled = prep.transform(stations)
    # ten sam zbiór jest używany przy każdym k dla obu algorytmów
    scaled.persist(StorageLevel.MEMORY_AND_DISK)
    n_stations = scaled.count()

    evaluator = ClusteringEvaluator(featuresCol="features", metricName="silhouette", distanceMeasure="squaredEuclidean")
    rows, best = [], {}
    for name, algorithm in ALGORITHMS.items():
        for k in cfg["k_values"]:
            model = algorithm(k=k, seed=SEED, maxIter=cfg["max_iter"], featuresCol="features").fit(scaled)
            silhouette = evaluator.evaluate(model.transform(scaled))
            sizes = model.summary.clusterSizes
            rows.append({"algorithm": name, "k": k, "silhouette": round(silhouette, 4),
                         "wssse": round(model.summary.trainingCost, 2),
                         "min_cluster": min(sizes), "max_cluster": max(sizes)})
            if name not in best or silhouette > best[name]["silhouette"]:
                best[name] = {"k": k, "silhouette": silhouette, "model": model, "sizes": sizes}
            print(f"{name} k={k}: silhouette={silhouette:.4f}")

    results = pd.DataFrame(rows)
    results.to_csv(out / "k_selection.csv", index=False)

    profiles = {}
    for name, info in best.items():
        PipelineModel(stages=prep.stages + [info["model"]]).write().overwrite() \
            .save(str(MODELS_DIR / "clustering" / name))
        assigned = info["model"].transform(scaled).withColumnRenamed("prediction", "cluster")
        profiles[name] = save_table(
            assigned.groupBy("cluster").agg(
                F.count("*").alias("stations"),
                F.round(F.avg("rides"), 0).alias("avg_rides"),
                *[F.round(F.avg(c), 3).alias(c) for c in FEATURES if c != "log_rides"],
            ).orderBy("cluster"),
            out / f"profiles_{name}.csv",
        )
        save_table(assigned.select("start_station_name", "lat", "lng", "rides", "cluster", *FEATURES[1:]),
                   out / f"stations_{name}.csv")

    final = max(best, key=lambda n: best[n]["silhouette"])
    km = best["kmeans"]["model"].transform(scaled).select("start_station_name", F.col("prediction").alias("kmeans"))
    bkm = best["bisecting_kmeans"]["model"].transform(scaled).select(
        "start_station_name", F.col("prediction").alias("bisecting_kmeans"))
    save_table(km.join(bkm, "start_station_name").groupBy("kmeans").pivot("bisecting_kmeans").count()
               .fillna(0).orderBy("kmeans"), out / "algorithm_crosstab.csv")
    scaled.unpersist()

    save_json(out / "metrics.json", {
        "problem": "grupowanie stacji startowych według profilu ruchu",
        "stations": n_stations,
        "min_station_rides": cfg["min_station_rides"],
        "features": FEATURES,
        "selection": "dla każdego algorytmu k z najwyższym silhouette; model końcowy = wyższy silhouette",
        "best": {n: {"k": b["k"], "silhouette": b["silhouette"], "cluster_sizes": b["sizes"]} for n, b in best.items()},
        "final_model": final,
    })

    fig_k, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, group in results.groupby("algorithm"):
        axes[0].plot(group["k"], group["silhouette"], marker="o", label=name)
        axes[1].plot(group["k"], group["wssse"], marker="o", label=name)
    axes[0].set(title="Silhouette w zależności od k", xlabel="k")
    axes[1].set(title="WSSSE (metoda łokcia)", xlabel="k")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(fig / "k_selection.png", dpi=120)
    plt.close()

    stations_pdf = pd.read_csv(out / f"stations_{final}.csv")
    plt.figure(figsize=(7, 8))
    for cluster, group in stations_pdf.groupby("cluster"):
        plt.scatter(group["lng"], group["lat"], s=6, label=f"klaster {cluster}")
    plt.title(f"Stacje według klastrów ({final}, k={best[final]['k']})")
    plt.xlabel("długość geogr.")
    plt.ylabel("szerokość geogr.")
    plt.legend(markerscale=3)
    plt.tight_layout()
    plt.savefig(fig / "stations_map.png", dpi=120)
    plt.close()

    profile = profiles[final].set_index("cluster")[[c for c in FEATURES if c != "log_rides"] + ["avg_rides"]]
    z = (profile - profile.mean()) / profile.std(ddof=0)
    plt.figure(figsize=(10, 4))
    plt.imshow(z.values, cmap="coolwarm", aspect="auto", vmin=-2, vmax=2)
    plt.xticks(range(len(z.columns)), z.columns, rotation=40, ha="right")
    plt.yticks(range(len(z.index)), [f"klaster {i}" for i in z.index])
    plt.colorbar(label="odchylenie od średniej klastrów (z-score)")
    plt.title("Profile klastrów")
    plt.tight_layout()
    plt.savefig(fig / "cluster_profiles.png", dpi=120)
    plt.close()

    save_run_info("05_clustering", spark, {"final_model": final})
    print(results.to_string(index=False))
    print(f"Model końcowy: {final} (k={best[final]['k']}, silhouette={best[final]['silhouette']:.4f})")
    print(profiles[final].to_string(index=False))
    spark.stop()


if __name__ == "__main__":
    main()
