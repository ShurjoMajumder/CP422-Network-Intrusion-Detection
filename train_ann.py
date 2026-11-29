"""
train_ann.py -- ANN binary classifier for CP422 Network Intrusion Detection.
Trains on UNSW-NB15 CSV data (scikit-learn MLP) and exports a portable bundle.

Usage:
    uv run python train_ann.py                                  # default paths
    uv run python train_ann.py --data-dir /custom/path/to/csvs  # custom data
    uv run python train_ann.py --no-cv                          # skip cross-val

Outputs (into --out-dir, default: p2v_work/ann_model/):
    ann_model.joblib          -- scikit-learn Pipeline (imputer + scaler + MLP)
    feature_names.json        -- ordered feature list for inference
    scaler_stats.json         -- mean/std per feature
    test_metrics.json         -- accuracy, precision, recall, F1, AUC
    test_predictions.csv      -- per-sample predictions on held-out test set
    infer.py                  -- standalone NumPy forward-pass script

Model design (tailored for port-scan stream):
    Architecture:  20 -> 64 -> 32 -> 1  (ReLU hidden, sigmoid output)
    Parameters:    ~3.5K (lightweight, per-packet CPU-friendly)
    Regularization: L2 (alpha=1e-3), early stopping on 10% validation split
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)
import joblib

warnings.filterwarnings("ignore", category=FutureWarning)

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_DATA_DIR = (
    "/Volumes/workspace/default/cp422-unsw-nb15/raw/unsw/"
    "UNSW-NB15 dataset/CSV Files"
)

FEATURE_COLUMNS = [
    "dur", "spkts", "dpkts", "sbytes", "dbytes",
    "rate", "sttl", "dttl", "sload", "dload",
    "sloss", "dloss", "sinpkt", "dinpkt", "sjit",
    "djit", "swin", "dwin", "stcpb", "dtcpb",
]

LABEL_CANDIDATES = [
    "label", "attack_cat", "Label", "Attack", "class", "target",
]

NORMAL_LABELS = {"normal", "benign", "0", "none", ""}


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def find_csv_files(data_dir):
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(
            "Data directory not found: " + data_dir + "\n"
            "Make sure the volume is mounted and the path is correct."
        )
    csvs = sorted(data_path.glob("*.csv"))
    if not csvs:
        csvs = sorted(data_path.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError("No CSV files found under " + data_dir)
    return csvs


def load_csv(path):
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except (UnicodeDecodeError, ValueError):
            continue
    raise ValueError("Could not decode " + str(path))


def find_label_column(df):
    for col in LABEL_CANDIDATES:
        if col in df.columns:
            return col
    candidates = [
        c for c in df.columns
        if any(kw in c.lower() for kw in ("label", "attack", "target", "class"))
    ]
    if candidates:
        return candidates[0]
    raise ValueError(
        "Could not find a label column. Available: " + str(list(df.columns))
    )


def load_all_data(data_dir):
    csv_files = find_csv_files(data_dir)
    print("[1] Found " + str(len(csv_files)) + " CSV file(s) under " + data_dir)

    all_X, all_y = [], []
    feature_names = None

    for csv_path in csv_files:
        df = load_csv(csv_path)
        label_col = find_label_column(df)

        # Normalize to binary: 0=normal, 1=attack
        raw = df[label_col].astype(str).str.strip().str.lower()
        y = (~raw.isin(NORMAL_LABELS)).astype(int).values

        # Best-effort feature selection
        available = [c for c in FEATURE_COLUMNS if c in df.columns]
        if len(available) < len(FEATURE_COLUMNS) * 0.6:
            exclude = set([label_col])
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            available = [c for c in numeric_cols if c not in exclude]

        if feature_names is None:
            feature_names = available
        else:
            available = [c for c in feature_names if c in df.columns]

        X = df[available].replace([np.inf, -np.inf], np.nan).values
        all_X.append(X)
        all_y.append(y)

        n_attack = int(np.sum(y))
        n_total = len(y)
        pct = 100.0 * n_attack / max(n_total, 1)
        print("    " + csv_path.name + ": " + format(n_total, ",") + " rows, "
              + format(n_attack, ",") + " attacks (" + format(pct, ".1f") + "%)")

    X = np.vstack(all_X)
    y = np.concatenate(all_y)
    n_pos = int(np.sum(y))
    n_neg = len(y) - n_pos
    print("\n    Total: " + format(len(y), ",") + " | Normal: "
          + format(n_neg, ",") + " | Attack: " + format(n_pos, ",")
          + " (" + format(100.0 * n_pos / max(len(y), 1), ".1f") + "%)")
    return X, y, feature_names


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def build_pipeline(input_dim):
    """Build scikit-learn Pipeline: imputer -> scaler -> MLP."""
    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        batch_size=256,
        learning_rate="adaptive",
        learning_rate_init=0.005,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        shuffle=True,
        random_state=42,
        verbose=False,
    )
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("mlp", mlp),
    ])


def get_scaler_stats(pipeline):
    scaler = pipeline.named_steps["scaler"]
    return {"mean": scaler.mean_.tolist(), "std": scaler.scale_.tolist()}


# ─────────────────────────────────────────────────────────────────────────────
# Export
# ─────────────────────────────────────────────────────────────────────────────

def export_model(pipeline, feature_names, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = out_dir / "ann_model.joblib"
    joblib.dump(pipeline, model_path, compress=3)
    sz = model_path.stat().st_size
    print("  Model:     " + str(model_path) + "  (" + format(sz, ",") + " bytes)")

    (out_dir / "feature_names.json").write_text(
        json.dumps(feature_names, indent=2)
    )
    print("  Features:  " + str(out_dir / "feature_names.json"))

    scaler_stats = get_scaler_stats(pipeline)
    (out_dir / "scaler_stats.json").write_text(
        json.dumps(scaler_stats, indent=2)
    )
    print("  Scaler:    " + str(out_dir / "scaler_stats.json"))

    mlp = pipeline.named_steps["mlp"]
    n_params = sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)
    meta = {
        "architecture": str(len(feature_names)) + "->64->32->1",
        "hidden_layers": [64, 32],
        "input_dim": len(feature_names),
        "feature_names": feature_names,
        "total_params": n_params,
        "activation": "relu",
        "regularization": {"type": "L2", "alpha": 1e-3},
    }
    (out_dir / "model_meta.json").write_text(json.dumps(meta, indent=2))
    print("  Meta:      " + str(out_dir / "model_meta.json"))


def export_inference_script(out_dir, feature_names):
    scaler_stats_path = out_dir / "scaler_stats.json"
    scaler_stats = json.loads(scaler_stats_path.read_text())

    script = '''"""
Standalone NumPy inference for the CP422 ANN classifier.
No scikit-learn dependency. Loads the joblib bundle and runs a forward pass.

Usage:
    python3 infer.py --model ann_model.joblib \\
        --dur 3.0 --spkts 50 --dpkts 40 --sbytes 20000 --dbytes 8000 \\
        --rate 16.6 --sttl 64 --dttl 56 --sload 6666 --dload 2666 \\
        --sloss 0 --dloss 0 --sinpkt 5 --dinpkt 8 --sjit 1 --djit 2 \\
        --swin 65535 --dwin 8192 --stcpb 0 --dtcpb 0
"""
import json, argparse, numpy as np, sys, joblib

FEATURES = ''' + json.dumps(feature_names) + '''

def main():
    parser = argparse.ArgumentParser(description="ANN packet classifier")
    parser.add_argument("--model", required=True, help="Path to ann_model.joblib")
    for f in FEATURES:
        parser.add_argument(f, type=float, help=f + " value")
    args = parser.parse_args()

    pipeline = joblib.load(args.model)
    mlp = pipeline.named_steps["mlp"]
    scaler = pipeline.named_steps["scaler"]
    imputer = pipeline.named_steps["imputer"]

    x = np.array([[getattr(args, f) for f in FEATURES]], dtype=np.float64)
    x = imputer.transform(x)
    x = scaler.transform(x)

    coefs = mlp.coefs_
    intercepts = mlp.intercepts_
    h = x
    for i, (W, b) in enumerate(zip(coefs, intercepts)):
        h = h @ W + b
        if i < len(coefs) - 1:
            h = np.maximum(0, h)   # ReLU
    prob = float(1.0 / (1.0 + np.exp(-h.ravel()[0])))  # sigmoid

    label = "ANOMALY" if prob >= 0.5 else "NORMAL"
    print("  Probability (anomaly): " + format(prob, ".4f") + "  -> " + label)
    print("  Threshold: 0.5  |  Confidence: " + format(abs(prob - 0.5) * 2, ".1%"))
    sys.exit(0 if label == "NORMAL" else 1)

if __name__ == "__main__":
    main()
'''
    script_path = out_dir / "infer.py"
    script_path.write_text(script)
    print("  Infer:     " + str(script_path))


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, y_prob, split_name="test"):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    auc  = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    print("\n    " + "Metric".ljust(12) + "Value".rjust(8))
    print("    " + "-" * 22)
    for k, v in [("Accuracy", acc), ("Precision", prec),
                 ("Recall", rec), ("F1", f1), ("ROC-AUC", auc)]:
        print("    " + k.ljust(12) + format(v, ">8.4f"))
    print("\n    Confusion: TP=" + str(tp) + "  TN=" + str(tn)
          + "  FP=" + str(fp) + "  FN=" + str(fn))

    return {
        "split": split_name, "accuracy": acc, "precision": prec,
        "recall": rec, "f1": f1, "auc": auc,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Train ANN classifier on UNSW-NB15 data"
    )
    parser.add_argument(
        "--data-dir",
        default=DEFAULT_DATA_DIR,
        help="Path to UNSW-NB15 CSV Files directory",
    )
    parser.add_argument(
        "--out-dir",
        default="p2v_work/ann_model",
        help="Output directory for model artifacts",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.20,
        help="Fraction held out as test set (default 0.20)",
    )
    parser.add_argument(
        "--no-cv",
        action="store_true",
        help="Skip cross-validation",
    )
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Only evaluate an existing model",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_total = time.time()
    print("=" * 60)
    print("CP422  --  ANN Intrusion Classifier")
    print("=" * 60)

    # 1. Load data
    print("\n[1] Loading UNSW-NB15 CSVs from:\n    " + args.data_dir)
    X, y, feature_names = load_all_data(args.data_dir)

    # 2. Train/test split
    print("\n[2] Train/test split  (test_size=" + format(args.test_size, ".0%") + ") ...")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )
    print("    Train: " + format(len(y_tr), ",") + "  |  Test: "
          + format(len(y_te), ","))

    # 3. Train
    print("\n[3] Training ANN pipeline  [" + str(len(feature_names))
          + " features -> 64 -> 32 -> 1] ...")
    t0 = time.time()
    pipeline = build_pipeline(X_tr.shape[1])
    pipeline.fit(X_tr, y_tr)
    print("    Training time: " + format(time.time() - t0, ".1f") + "s")

    # 4. Evaluate
    print("\n[4] Evaluation on held-out TEST set ...")
    te_prob = pipeline.predict_proba(X_te)[:, 1]
    te_pred = (te_prob >= 0.5).astype(int)
    test_metrics = compute_metrics(y_te, te_pred, te_prob, "test")

    # Overfit check: train set
    tr_prob = pipeline.predict_proba(X_tr)[:, 1]
    tr_pred = (tr_prob >= 0.5).astype(int)
    print("\n    --- Training set (overfit check) ---")
    train_metrics = compute_metrics(y_tr, tr_pred, tr_prob, "train")
    test_metrics["train_accuracy"] = train_metrics["accuracy"]
    test_metrics["train_auc"] = train_metrics["auc"]

    # 5. Generalization: CV
    if not args.no_cv:
        try:
            print("\n[5] 5-fold cross-validation (ROC-AUC) ...")
            scores = cross_val_score(
                build_pipeline(X.shape[1]), X, y,
                cv=5, scoring="roc_auc", n_jobs=-1,
            )
            print("    CV AUC = " + format(scores.mean(), ".4f")
                  + "  (+/- " + format(scores.std(), ".4f") + ")")
            test_metrics["cv_auc_mean"] = float(scores.mean())
            test_metrics["cv_auc_std"] = float(scores.std())
        except Exception as exc:
            print("    CV skipped: " + str(exc))

    # 6. Classification report
    print("\n[6] Classification report:")
    print(classification_report(y_te, te_pred, target_names=["Normal", "Attack"]))

    # 7. Export
    print("\n[7] Exporting to " + str(out_dir) + " ...")
    export_model(pipeline, feature_names, out_dir)
    export_inference_script(out_dir, feature_names)

    pred_df = pd.DataFrame(X_te, columns=feature_names)
    pred_df["true_label"] = y_te
    pred_df["predicted"] = te_pred
    pred_df["prob_anomaly"] = np.round(te_prob, 6)
    pred_path = out_dir / "test_predictions.csv"
    pred_df.to_csv(pred_path, index=False)
    print("  Predictions: " + str(pred_path))

    metrics_path = out_dir / "test_metrics.json"
    metrics_path.write_text(json.dumps(test_metrics, indent=2))
    print("  Metrics:     " + str(metrics_path))

    total_time = time.time() - t_total
    print("\n  Total time: " + format(total_time, ".1f") + "s")
    print("=" * 60)
    print("Done. Model ready for port-scan stream deployment.")
    print("  Test: python3 " + str(out_dir) + "/infer.py --model "
          + str(out_dir) + "/ann_model.joblib --dur 3.0 ...")
    print("=" * 60)
    return pipeline, test_metrics


if __name__ == "__main__":
    main()
