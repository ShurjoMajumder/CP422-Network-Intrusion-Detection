"""
train_ann_pyspark.py — ANN classifier using PySpark MLlib (team requirement:
no scikit-learn; use pyspark.ml.MultilayerPerceptronClassifier).

Trains on UNSW-NB15 CSV files and saves a portable model bundle that can be
loaded from the port-scan stream or Databricks.

Usage:
    uv pip install pyspark
    uv run python train_ann_pyspark.py --data-dir "C:\\Users\\maazm\\Downloads"

On Databricks the same script works with a volume path:
    ... train_ann_pyspark.py --data-dir "/Volumes/workspace/default/cp422-unsw-nb15/raw/unsw/UNSW-NB15 dataset/CSV Files/Training and Testing Sets"

Outputs (into --out-dir, default: p2v_work/ann_model_pyspark/):
    <out-dir>/ann_pyspark_model/   — saved PySpark ML model bundle
    <out-dir>/feature_names.json   — ordered feature list
    <out-dir>/test_metrics.json    — accuracy, precision, recall, F1, AUC
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import numpy as np

from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.classification import MultilayerPerceptronClassifier
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_COLUMNS = [
    "dur", "spkts", "dpkts", "sbytes", "dbytes",
    "rate", "sttl", "dttl", "sload", "dload",
    "sloss", "dloss", "sinpkt", "dinpkt", "sjit",
    "djit", "swin", "dwin", "stcpb", "dtcpb",
]

LABEL_CANDIDATES = ["label", "attack_cat", "Label", "Attack", "class", "target"]
NORMAL_LABELS = {"normal", "benign", "0", "none", ""}


# ─────────────────────────────────────────────────────────────────────────────
# Data loading (pandas for CSV parsing, then back to Spark for training)
# ─────────────────────────────────────────────────────────────────────────────

def find_csv_files(data_dir):
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(
            "Data directory not found: " + data_dir
        )
    csvs = sorted(data_path.glob("*.csv"))
    if not csvs:
        csvs = sorted(data_path.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError("No CSV files found under " + data_dir)
    return csvs


def find_label_column(df):
    for c in LABEL_CANDIDATES:
        if c in df.columns:
            return c
    candidates = [
        c for c in df.columns
        if any(kw in c.lower() for kw in ("label", "attack", "target", "class"))
    ]
    if candidates:
        return candidates[0]
    raise ValueError("No label column found. Columns: " + str(list(df.columns)))


def load_data(data_dir):
    csv_files = find_csv_files(data_dir)
    print("[1] Found " + str(len(csv_files)) + " CSV file(s) under " + data_dir)

    frames = []
    feature_names = None
    for csv_path in csv_files:
        df = pd.read_csv(csv_path, low_memory=False)
        label_col = find_label_column(df)

        raw = df[label_col].astype(str).str.strip().str.lower()
        y = (~raw.isin(NORMAL_LABELS)).astype(int)

        available = [c for c in FEATURE_COLUMNS if c in df.columns]
        if len(available) < len(FEATURE_COLUMNS) * 0.6:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            available = [c for c in numeric_cols if c != label_col]

        if feature_names is None:
            feature_names = available
        else:
            feature_names = [c for c in feature_names if c in df.columns]

        out = df[available].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        out["label"] = y.values
        frames.append(out)

        n = len(out)
        na = int(out["label"].sum())
        print("    " + csv_path.name + ": " + format(n, ",") + " rows, "
              + format(na, ",") + " attacks (" + format(100.0 * na / n, ".1f") + "%)")

    data = pd.concat(frames, ignore_index=True)
    y = data["label"]
    print("\n    Total: " + format(len(data), ",")
          + " | Normal: " + format(int((y == 0).sum()), ",")
          + " | Attack: " + format(int((y == 1).sum()), ","))
    return data, feature_names


# ─────────────────────────────────────────────────────────────────────────────
# Spark training
# ─────────────────────────────────────────────────────────────────────────────

def build_pipeline(feature_names, n_features):
    assembler = VectorAssembler(
        inputCols=feature_names,
        outputCol="features",
        handleInvalid="skip",
    )
    scaler = StandardScaler(
        inputCol="features",
        outputCol="scaledFeatures",
        withMean=True,
        withStd=True,
    )
    mlp = MultilayerPerceptronClassifier(
        labelCol="label",
        featuresCol="scaledFeatures",
        layers=[n_features, 64, 32, 1],
        blockSize=128,
        maxIter=100,
        seed=1234,
        regParam=1e-3,
        regParamType="l2",
    )
    return Pipeline(stages=[assembler, scaler, mlp]), mlp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        default="C:/Users/maazm/Downloads",
        help="Folder containing the UNSW-NB15 CSV files",
    )
    parser.add_argument(
        "--out-dir",
        default="p2v_work/ann_model_pyspark",
        help="Where to save the model bundle and metrics",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("=" * 60)
    print("CP422  --  ANN Intrusion Classifier  (PySpark MLlib)")
    print("=" * 60)

    # 1. Load CSVs
    data, feature_names = load_data(args.data_dir)

    # 2. Spark session + DataFrame
    print("\n[2] Starting Spark ...")
    spark = (
        SparkSession.builder
        .master("local[*]")
        .appName("cp422-ann")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
    df = spark.createDataFrame(data)
    n_features = len(feature_names)
    print("    " + format(len(df), ",") + " rows, " + str(n_features) + " features")

    # 3. Train/test split
    print("\n[3] 80/20 train-test split ...")
    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    print("    Train: " + format(train_df.count(), ",")
          + "  |  Test: " + format(test_df.count(), ","))

    # 4. Train
    print("\n[4] Training ANN  [" + str(n_features) + " -> 64 -> 32 -> 1] ...")
    pipeline, _ = build_pipeline(feature_names, n_features)
    t1 = time.time()
    model = pipeline.fit(train_df)
    print("    Training time: " + format(time.time() - t1, ".1f") + "s")

    # 5. Evaluate
    print("\n[5] Test set metrics ...")
    preds = model.transform(test_df)

    acc_eval = MulticlassClassificationEvaluator(labelCol="label", metricName="accuracy")
    f1_eval = MulticlassClassificationEvaluator(labelCol="label", metricName="f1")
    prec_eval = MulticlassClassificationEvaluator(labelCol="label", metricName="weightedPrecision")
    rec_eval = MulticlassClassificationEvaluator(labelCol="label", metricName="weightedRecall")
    auc_eval = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )

    metrics = {
        "accuracy": acc_eval.evaluate(preds),
        "f1": f1_eval.evaluate(preds),
        "precision": prec_eval.evaluate(preds),
        "recall": rec_eval.evaluate(preds),
        "auc": auc_eval.evaluate(preds),
    }
    for k, v in metrics.items():
        print("    " + k.ljust(12) + format(v, ">8.4f"))

    # 6. Save
    print("\n[6] Saving model to " + str(out_dir) + " ...")
    model_path = out_dir / "ann_pyspark_model"
    model.write().overwrite().save(str(model_path))
    print("  Model:  " + str(model_path))

    (out_dir / "feature_names.json").write_text(json.dumps(feature_names))
    print("  Features: " + str(out_dir / "feature_names.json"))

    metrics["n_features"] = n_features
    metrics["layers"] = [n_features, 64, 32, 1]
    metrics["total_params"] = (
        n_features * 64 + 64 + 64 * 32 + 32 + 32 * 1 + 1
    )
    (out_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("  Metrics: " + str(out_dir / "test_metrics.json"))

    spark.stop()
    print("\n  Total time: " + format(time.time() - t0, ".1f") + "s")
    print("=" * 60)
    print("Done. Model saved to: " + str(model_path))
    print("=" * 60)


if __name__ == "__main__":
    main()
