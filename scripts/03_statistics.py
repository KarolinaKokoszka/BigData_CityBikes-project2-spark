"""Statystyki opisowe, rozkłady, korelacje i zależności między atrybutami."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pyspark import StorageLevel
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.stat import ChiSquareTest, Correlation
from pyspark.sql import functions as F

from spark_app.common import CLEAN_PATH, CONFIG, SEED, get_spark, output_dir, save_json, save_run_info, save_table

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
CORR_COLUMNS = ["duration_min", "distance_km", "hour", "is_weekend", "round_trip", "is_electric", "is_casual"]


def correlation_matrix(df, method: str) -> pd.DataFrame:
    vectors = VectorAssembler(inputCols=CORR_COLUMNS, outputCol="v").transform(df).select("v")
    matrix = Correlation.corr(vectors, "v", method).first()[0].toArray()
    return pd.DataFrame(matrix, index=CORR_COLUMNS, columns=CORR_COLUMNS).round(4)


def bar_by_member(pdf: pd.DataFrame, x: str, title: str, path: Path, order=None) -> None:
    pivot = pdf.pivot(index=x, columns="member_casual", values="rides").fillna(0)
    if order:
        pivot = pivot.reindex(order)
    pivot.plot(kind="bar", figsize=(9, 4), title=title)
    plt.ylabel("liczba przejazdów")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def main() -> None:
    spark = get_spark("citibike-statistics")
    out = output_dir("statistics")
    fig = out / "figures"

    df = spark.read.parquet(str(CLEAN_PATH))
    # na tym samym zbiorze liczymy kilkanaście agregacji
    df.persist(StorageLevel.MEMORY_AND_DISK)
    total = df.count()

    # 1. podstawowe statystyki
    save_table(df.select("duration_min", "distance_km").describe(), out / "describe.csv")
    probs = [0.01, 0.25, 0.5, 0.75, 0.99]
    quantiles = df.approxQuantile(["duration_min", "distance_km"], probs, 0.001)
    pd.DataFrame(quantiles, index=["duration_min", "distance_km"], columns=[f"q{int(p * 100)}" for p in probs]) \
        .to_csv(out / "quantiles.csv")

    by_member = save_table(
        df.groupBy("member_casual").agg(
            F.count("*").alias("rides"),
            F.round(F.avg("duration_min"), 2).alias("avg_duration_min"),
            F.round(F.percentile_approx("duration_min", 0.5), 2).alias("median_duration_min"),
            F.round(F.avg("distance_km"), 2).alias("avg_distance_km"),
            F.round(F.avg("is_electric"), 3).alias("electric_share"),
            F.round(F.avg("is_weekend"), 3).alias("weekend_share"),
            F.round(F.avg("round_trip"), 3).alias("round_trip_share"),
        ).orderBy("member_casual"),
        out / "by_member_type.csv",
    )

    # 2. rozkłady
    by_month = save_table(df.groupBy("month", "member_casual").agg(F.count("*").alias("rides")).orderBy("month"),
                          out / "rides_by_month.csv")
    by_hour = save_table(df.groupBy("hour", "member_casual").agg(F.count("*").alias("rides")).orderBy("hour"),
                         out / "rides_by_hour.csv")
    by_day = save_table(df.groupBy("day_of_week", "member_casual").agg(F.count("*").alias("rides")),
                        out / "rides_by_day.csv")
    save_table(df.groupBy("rideable_type", "member_casual").agg(F.count("*").alias("rides")),
               out / "rides_by_bike_type.csv")
    duration_hist = save_table(
        df.withColumn("bucket", F.least(F.floor(F.col("duration_min") / 5) * 5, F.lit(60)))
        .groupBy("bucket", "member_casual").agg(F.count("*").alias("rides")).orderBy("bucket"),
        out / "duration_histogram.csv",
    )
    save_table(
        df.withColumn("bucket", F.least(F.floor(F.col("distance_km") / 0.5) * 0.5, F.lit(8.0)))
        .groupBy("bucket", "member_casual").agg(F.count("*").alias("rides")).orderBy("bucket"),
        out / "distance_histogram.csv",
    )

    # 3. korelacje: Pearson na całości, Spearman (wymaga sortowania) na próbie
    pearson = correlation_matrix(df, "pearson")
    pearson.to_csv(out / "correlation_pearson.csv")
    sample = df.sample(fraction=CONFIG["statistics"]["spearman_sample_fraction"], seed=SEED)
    correlation_matrix(sample, "spearman").to_csv(out / "correlation_spearman.csv")

    # 4. zależność typu klienta od atrybutów kategorycznych (test chi-kwadrat + V Craméra)
    categorical = ["is_electric", "dow", "month", "hour", "is_weekend"]
    chi_input = VectorAssembler(inputCols=categorical, outputCol="features").transform(
        df.withColumn("dow", F.dayofweek("started_at")).withColumn("label", F.col("is_casual").cast("double"))
    )
    chi = ChiSquareTest.test(chi_input, "features", "label").first()
    chi_rows = []
    for i, name in enumerate(categorical):
        statistic = float(chi.statistics[i])
        chi_rows.append({
            "atrybut": name,
            "chi2": round(statistic, 1),
            "stopnie_swobody": int(chi.degreesOfFreedom[i]),
            "p_value": float(chi.pValues[i]),
            "v_cramera": round((statistic / total) ** 0.5, 4),
        })
    pd.DataFrame(chi_rows).to_csv(out / "chi_square_member_type.csv", index=False)
    df.unpersist()

    # wykresy z małych, zagregowanych tabel
    bar_by_member(by_month, "month", "Przejazdy w miesiącach", fig / "rides_by_month.png")
    bar_by_member(by_day, "day_of_week", "Przejazdy w dniach tygodnia", fig / "rides_by_day.png", order=DAYS)

    hour_pivot = by_hour.pivot(index="hour", columns="member_casual", values="rides")
    (hour_pivot / hour_pivot.sum()).plot(figsize=(9, 4), title="Rozkład godzin startu (udział w grupie)")
    plt.ylabel("udział przejazdów")
    plt.tight_layout()
    plt.savefig(fig / "rides_by_hour.png", dpi=120)
    plt.close()

    dur_pivot = duration_hist.pivot(index="bucket", columns="member_casual", values="rides")
    (dur_pivot / dur_pivot.sum()).plot(kind="bar", figsize=(9, 4), title="Rozkład czasu przejazdu (koszyki 5 min, 60 = 60+)")
    plt.ylabel("udział przejazdów")
    plt.tight_layout()
    plt.savefig(fig / "duration_histogram.png", dpi=120)
    plt.close()

    plt.figure(figsize=(7, 6))
    plt.imshow(pearson.values, cmap="coolwarm", vmin=-1, vmax=1)
    plt.xticks(range(len(CORR_COLUMNS)), CORR_COLUMNS, rotation=45, ha="right")
    plt.yticks(range(len(CORR_COLUMNS)), CORR_COLUMNS)
    for i in range(len(CORR_COLUMNS)):
        for j in range(len(CORR_COLUMNS)):
            plt.text(j, i, f"{pearson.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.colorbar()
    plt.title("Korelacja Pearsona")
    plt.tight_layout()
    plt.savefig(fig / "correlation_pearson.png", dpi=120)
    plt.close()

    save_json(out / "summary.json", {"rides": total, "by_member_type": by_member.to_dict(orient="records")})
    save_run_info("03_statistics", spark)
    print(f"Przejazdów po czyszczeniu: {total:,}")
    print(by_member.to_string(index=False))
    print(f"Wyniki statystyk zapisane w {out}")
    spark.stop()


if __name__ == "__main__":
    main()
