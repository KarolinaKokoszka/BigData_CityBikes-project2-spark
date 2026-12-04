"""Wczytanie CSV do Spark DataFrame, raport jakości, czyszczenie i wyliczenie cech."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pyspark import StorageLevel
from pyspark.sql import functions as F
from pyspark.sql import types as T

from spark_app.common import CLEAN_PATH, CONFIG, RAW_DIR, get_spark, output_dir, save_json, save_run_info

SCHEMA = T.StructType(
    [
        T.StructField("ride_id", T.StringType()),
        T.StructField("rideable_type", T.StringType()),
        T.StructField("started_at", T.StringType()),
        T.StructField("ended_at", T.StringType()),
        T.StructField("start_station_name", T.StringType()),
        T.StructField("start_station_id", T.StringType()),
        T.StructField("end_station_name", T.StringType()),
        T.StructField("end_station_id", T.StringType()),
        T.StructField("start_lat", T.DoubleType()),
        T.StructField("start_lng", T.DoubleType()),
        T.StructField("end_lat", T.DoubleType()),
        T.StructField("end_lng", T.DoubleType()),
        T.StructField("member_casual", T.StringType()),
    ]
)

REQUIRED = ["ride_id", "rideable_type", "started_at", "ended_at", "member_casual",
            "start_lat", "start_lng", "end_lat", "end_lng"]


def haversine_km(lat1, lng1, lat2, lng2):
    dlat = F.radians(lat2 - lat1)
    dlng = F.radians(lng2 - lng1)
    a = F.pow(F.sin(dlat / 2), 2) + F.cos(F.radians(lat1)) * F.cos(F.radians(lat2)) * F.pow(F.sin(dlng / 2), 2)
    return 2 * 6371.0 * F.asin(F.sqrt(a))


def main() -> None:
    spark = get_spark("citibike-prepare")
    c = CONFIG["cleaning"]
    out = output_dir("quality")

    raw = (
        spark.read.option("header", True).schema(SCHEMA).csv(str(RAW_DIR / "csv" / "*" / "*.csv"))
        # niepoprawny format daty daje null, więc liczy się razem z brakami
        .withColumn("started_at", F.to_timestamp("started_at"))
        .withColumn("ended_at", F.to_timestamp("ended_at"))
    )
    # surowe dane są czytane kilka razy (profil, braki, duplikaty), więc trzymamy je w pamięci/na dysku
    raw.persist(StorageLevel.MEMORY_AND_DISK)
    total_rows = raw.count()

    null_counts = raw.select(
        [F.sum(F.col(col).isNull().cast("int")).alias(col) for col in raw.columns]
    ).first().asDict()

    steps = []
    complete = raw.dropna(subset=REQUIRED)
    steps.append(("usunięcie wierszy z brakami w kluczowych polach", complete.count()))

    deduplicated = complete.dropDuplicates(["ride_id"])
    deduplicated.persist(StorageLevel.MEMORY_AND_DISK)
    steps.append(("usunięcie duplikatów ride_id", deduplicated.count()))
    raw.unpersist()

    duration = (F.col("ended_at").cast("double") - F.col("started_at").cast("double")) / 60.0

    def in_bbox(lat, lng):
        return F.col(lat).between(c["lat_min"], c["lat_max"]) & F.col(lng).between(c["lng_min"], c["lng_max"])

    conditions = [
        # archiwum miesiąca zawiera też przejazdy rozpoczęte w ostatnich minutach poprzedniego miesiąca
        ("start przejazdu poza wybranymi miesiącami",
         F.date_format("started_at", "yyyyMM").isin(CONFIG["data"]["months"])),
        ("niepoprawne kategorie member_casual / rideable_type",
         F.col("member_casual").isin(c["valid_member_types"]) & F.col("rideable_type").isin(c["valid_bike_types"])),
        (f"czas przejazdu poza zakresem {c['min_duration_min']}-{c['max_duration_min']} min",
         duration.between(c["min_duration_min"], c["max_duration_min"])),
        ("współrzędne poza obszarem Nowego Jorku",
         in_bbox("start_lat", "start_lng") & in_bbox("end_lat", "end_lng")),
    ]
    # liczności po kolejnych filtrach liczone w jednym przejściu po danych
    cumulative, aggregations = F.lit(True), []
    for index, (_name, condition) in enumerate(conditions):
        cumulative = cumulative & condition
        aggregations.append(F.sum(cumulative.cast("int")).alias(f"s{index}"))
    counts = deduplicated.agg(*aggregations).first()
    steps += [(name, counts[f"s{i}"]) for i, (name, _cond) in enumerate(conditions)]

    clean = (
        deduplicated.filter(cumulative)
        .fillna("unknown", subset=["start_station_name", "end_station_name"])
        .withColumn("duration_min", duration)
        .withColumn("distance_km", haversine_km(F.col("start_lat"), F.col("start_lng"), F.col("end_lat"), F.col("end_lng")))
        .withColumn("hour", F.hour("started_at"))
        .withColumn("day_of_week", F.date_format("started_at", "E"))
        .withColumn("is_weekend", F.dayofweek("started_at").isin(1, 7).cast("int"))
        .withColumn("month", F.month("started_at"))
        .withColumn("round_trip", ((F.col("start_station_name") == F.col("end_station_name"))
                                   & (F.col("start_station_name") != "unknown")).cast("int"))
        .withColumn("is_electric", (F.col("rideable_type") == "electric_bike").cast("int"))
        .withColumn("is_casual", (F.col("member_casual") == "casual").cast("int"))
        .select("ride_id", "rideable_type", "member_casual", "started_at", "start_station_name",
                "end_station_name", "start_lat", "start_lng", "end_lat", "end_lng", "duration_min", "distance_km", "hour",
                "day_of_week", "is_weekend", "month", "round_trip", "is_electric", "is_casual")
    )
    clean.repartition(32).write.mode("overwrite").parquet(str(CLEAN_PATH))
    deduplicated.unpersist()

    report_steps, previous = [], total_rows
    for name, rows in steps:
        report_steps.append({"krok": name, "wiersze_po": rows, "usunieto": previous - rows})
        previous = rows
    report = {
        "wiersze_wejsciowe": total_rows,
        "braki_w_kolumnach": null_counts,
        "kroki_czyszczenia": report_steps,
        "wiersze_po_czyszczeniu": previous,
        "procent_usunietych": round(100 * (total_rows - previous) / total_rows, 3),
        "braki_nazw_stacji_uzupelnione_jako_unknown": True,
    }
    save_json(out / "quality_report.json", report)
    save_run_info("02_prepare_data", spark, {"clean_rows": previous})

    print(f"Wiersze wejściowe: {total_rows:,}")
    for step in report_steps:
        print(f"- {step['krok']}: zostało {step['wiersze_po']:,} (usunięto {step['usunieto']:,})")
    print(f"Czyste dane zapisane do {CLEAN_PATH}")
    spark.stop()


if __name__ == "__main__":
    main()
