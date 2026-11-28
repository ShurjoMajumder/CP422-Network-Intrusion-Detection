"""Stage 3: score all flows with the saved model; persist anomalous flows to the triage DB.

Usage: spark-submit score_batch.py [--flows P] [--model-dir P] [--db URL]
"""
import argparse

from pyspark.ml import PipelineModel
from pyspark.ml.clustering import KMeansModel
from pyspark.sql import functions as F

import config
import db
from features import add_features
from scoring import add_scores, load_json

OUT_COLS = ["srcip", "sport", "dstip", "dsport", "proto", "state", "service", "dur", "sbytes", "dbytes",
            "spkts", "dpkts", "stime", "cluster", "anomaly_score", "attack_cat", "label"]


def main(flows: str = config.FLOWS_PARQUET, model_dir: str = config.MODEL_DIR, db_url: str = config.DB_URL) -> None:
    spark = config.get_spark("ids-score-batch")
    thr = load_json(spark, f"{model_dir}/metrics_json")["threshold"]
    pipe = PipelineModel.load(f"{model_dir}/pipeline")
    km = KMeansModel.load(f"{model_dir}/kmeans")

    raw = spark.read.parquet(flows)
    disp = ["sbytes", "dbytes", "spkts", "dpkts", "dur"]  # add_features() log-transforms these in place
    raw = raw.withColumns({f"raw_{c}": F.col(c) for c in disp})  # keep original values for triage display
    scored = add_scores(pipe.transform(add_features(raw)), km, thr).where("is_anomaly")
    out = (scored.withColumn("stime", F.date_format("stime", "yyyy-MM-dd HH:mm:ss"))
           .select(*[F.col(f"raw_{c}").alias(c) if c in disp else F.col(c) for c in OUT_COLS]))

    db.write_df(out, "anomalies", db_url, mode="overwrite")
    print(f"anomalies persisted to {db_url}")
    spark.stop()


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flows", default=config.FLOWS_PARQUET)
    ap.add_argument("--model-dir", default=config.MODEL_DIR)
    ap.add_argument("--db", dest="db_url", default=config.DB_URL)
    return ap.parse_args()


if __name__ == "__main__":
    main(**vars(_parse_args()))
