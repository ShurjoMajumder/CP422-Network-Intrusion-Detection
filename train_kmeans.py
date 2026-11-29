"""Stage 2: fit preprocessing + K-Means, derive anomaly threshold, evaluate against Label/attack_cat.

Anomaly rule: flow is anomalous if Euclidean distance to its nearest centroid > q-quantile of the
distances observed on the training set. Default trains on Label==0 only (normal-profile model).

Usage: spark-submit train_kmeans.py [--k 8] [--train-on normal|all] [--quantile 0.99] [--select-k 4,8,12]
"""
import argparse
from collections.abc import Iterable

from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.sql import functions as F

import config
from features import add_features, build_pipeline
from scoring import add_scores, save_json


def main(
    flows: str = config.FLOWS_PARQUET,
    model_dir: str = config.MODEL_DIR,
    k: int = 8,
    select_k: str | Iterable[int] = "",
    train_on: str = "normal",
    quantile: float = 0.99,
    max_iter: int = 50,
) -> None:
    """select_k: comma string ("4,8,12") or iterable of ints; if non-empty, picks k by max silhouette."""
    if train_on not in ("normal", "all"):
        raise ValueError(f"train_on must be 'normal' or 'all', got {train_on!r}")
    candidate_ks = [int(x) for x in select_k.split(",") if x.strip()] if isinstance(select_k, str) else list(select_k)

    spark = config.get_spark("ids-train-kmeans")
    df = add_features(spark.read.parquet(flows))
    train = df.where(F.col("label") == 0) if train_on == "normal" else df

    pipe = build_pipeline().fit(train)
    train_f = pipe.transform(train).select("features").cache()

    if candidate_ks:
        ev = ClusteringEvaluator(featuresCol="features", predictionCol="prediction", metricName="silhouette")
        samp = train_f.sample(False, 0.1, config.SEED).cache()
        scores = {}
        for kk in candidate_ks:
            m = KMeans(k=kk, seed=config.SEED, maxIter=max_iter, featuresCol="features").fit(samp)
            scores[kk] = ev.evaluate(m.transform(samp))
            print(f"k={kk} silhouette={scores[kk]:.4f}")
        k = max(scores, key=scores.get)
        print(f"selected k={k}")

    km = KMeans(k=k, seed=config.SEED, maxIter=max_iter, featuresCol="features", initMode="k-means||").fit(train_f)

    # Threshold from training-set distance distribution
    thr_df = add_scores(train_f, km, float("inf"))
    threshold = thr_df.approxQuantile("anomaly_score", [quantile], 1e-4)[0]

    # Evaluate on ALL flows (attacks included)
    scored = add_scores(pipe.transform(df), km, threshold).cache()
    cm = {(r["label"], r["is_anomaly"]): r["count"] for r in scored.groupBy("label", "is_anomaly").count().collect()}
    tp, fp, fn, tn = cm.get((1, True), 0), cm.get((0, True), 0), cm.get((1, False), 0), cm.get((0, False), 0)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    metrics = {
        "k": k, "train_on": train_on, "quantile": quantile, "threshold": threshold,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec, "f1": f1,
    }
    print(metrics)
    print("-- detection rate by attack_cat (avg(is_anomaly)) --")
    scored.groupBy("attack_cat").agg(F.count("*").alias("n"), F.round(F.avg(F.col("is_anomaly").cast("int")), 4).alias("flag_rate")) \
        .orderBy(F.desc("n")).show(20, truncate=False)
    print("-- cluster profile --")
    scored.groupBy("cluster").agg(F.count("*").alias("n"), F.round(F.avg("label"), 4).alias("attack_frac"),
                                  F.round(F.avg("anomaly_score"), 4).alias("mean_dist")).orderBy("cluster").show(50)

    pipe.write().overwrite().save(f"{model_dir}/pipeline")
    km.write().overwrite().save(f"{model_dir}/kmeans")
    save_json(spark, metrics, f"{model_dir}/metrics_json")
    # spark.stop()


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flows", default=config.FLOWS_PARQUET)
    ap.add_argument("--model-dir", default=config.MODEL_DIR)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--select-k", default="", help="comma list; picks k with max silhouette on a 10%% sample")
    ap.add_argument("--train-on", choices=["normal", "all"], default="normal")
    ap.add_argument("--quantile", type=float, default=0.99)
    ap.add_argument("--max-iter", type=int, default=50)
    return ap.parse_args()


if __name__ == "__main__":
    main(**vars(_parse_args()))
