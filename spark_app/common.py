from __future__ import annotations

import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((PROJECT_ROOT / "config.json").read_text(encoding="utf-8"))
SEED = CONFIG["seed"]

# ciężkie dane można trzymać poza Google Drive (np. DATA_DIR=/content/data w Colab)
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
CLEAN_PATH = DATA_DIR / "clean" / "trips.parquet"
ML_DIR = DATA_DIR / "ml"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"


def get_spark(app_name: str):
    from pyspark.sql import SparkSession

    conf = dict(CONFIG["spark"]["conf"])
    if os.getenv("SPARK_DRIVER_MEMORY"):
        conf["spark.driver.memory"] = os.environ["SPARK_DRIVER_MEMORY"]

    builder = SparkSession.builder.appName(app_name).master(CONFIG["spark"]["master"])
    for key, value in conf.items():
        builder = builder.config(key, value)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def output_dir(name: str) -> Path:
    path = OUTPUTS_DIR / name
    (path / "figures").mkdir(parents=True, exist_ok=True)
    return path


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def save_table(df, path: Path):
    """Zapisuje mały, zagregowany DataFrame Sparka do CSV i zwraca go jako pandas."""
    pdf = df.toPandas()
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf.to_csv(path, index=False)
    return pdf


def save_run_info(step: str, spark, extra: dict | None = None) -> None:
    save_json(
        OUTPUTS_DIR / "run_info" / f"{step}.json",
        {
            "step": step,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "spark_version": spark.version,
            "python_version": platform.python_version(),
            "seed": SEED,
            "config": CONFIG,
            **(extra or {}),
        },
    )
