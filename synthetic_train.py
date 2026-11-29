"""
synthetic_train.py -- Trains the ANN classifier on synthetic UNSW-NB15-style data.
No external data files needed. Just run:

    uv run python synthetic_train.py

Outputs go to: p2v_work/ann_model/
"""

import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import joblib

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# 1. Generate synthetic UNSW-NB15-style data
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_NAMES = [
    "dur", "spkts", "dpkts", "sbytes", "dbytes",
    "rate", "sttl", "dttl", "sload", "dload",
    "sloss", "dloss", "sinpkt", "dinpkt", "sjit",
    "djit", "swin", "dwin", "stcpb", "dtcpb",
]

N_FEATURES = len(FEATURE_NAMES)
np.random.seed(42)


def _clip(v, lo, hi):
    return max(lo, min(hi, v))


def _tn(mean, std, lo=0.0, hi=None):
    v = mean + np.random.randn() * std
    return _clip(v, lo, hi if hi is not None else v + 1e9)


def gen_normal(n):
    X = np.empty((n, N_FEATURES))
    for i in range(n):
        dur = _tn(1.5, 2.0, 0.01)
        spkts = max(1, int(_tn(20, 30, 1)))
        dpkts = max(1, int(_tn(20, 30, 1)))
        sbytes = spkts * _tn(400, 300, 40)
        dbytes = dpkts * _tn(400, 300, 40)
        rate = spkts / max(dur, 0.01)
        sttl = int(_tn(64, 16, 32))
        dttl = int(_tn(56, 12, 32))
        sload = sbytes / max(dur, 0.01)
        dload = dbytes / max(dur, 0.01)
        sloss = int(_tn(1, 1.5, 0))
        dloss = int(_tn(1, 1.5, 0))
        sinpkt = _tn(5, 4, 0.1)
        dinpkt = _tn(5, 4, 0.1)
        sjit = _tn(1, 2, 0)
        djit = _tn(1, 2, 0)
        swin = int(_tn(8192, 4096, 1024))
        dwin = int(_tn(8192, 4096, 1024))
        stcpb = _tn(2e8, 1e8, 0)
        dtcpb = _tn(2e8, 1e8, 0)
        X[i] = [dur, spkts, dpkts, sbytes, dbytes, rate,
                sttl, dttl, sload, dload, sloss, dloss,
                sinpkt, dinpkt, sjit, djit, swin, dwin, stcpb, dtcpb]
    return X


def gen_portscan(n):
    X = np.empty((n, N_FEATURES))
    for i in range(n):
        spkts = 1
        dpkts = max(1, int(_tn(1, 0.3, 1)))
        sbytes = _tn(60, 20, 40)
        dbytes = _tn(40, 15, 20)
        dur = _tn(0.05, 0.1, 0.001)
        rate = spkts / max(dur, 0.001)
        sttl = int(_tn(64, 10, 32))
        dttl = int(_tn(60, 10, 32))
        sload = sbytes / max(dur, 0.001)
        dload = dbytes / max(dur, 0.001)
        sloss = int(_tn(0, 0.5, 0))
        dloss = int(_tn(0, 0.5, 0))
        sinpkt = _tn(0.5, 0.3, 0.01)
        dinpkt = _tn(0.5, 0.3, 0.01)
        sjit = _tn(0.1, 0.2, 0)
        djit = _tn(0.1, 0.2, 0)
        swin = int(_tn(65535, 0, 65535))
        dwin = int(_tn(0, 0, 0))
        stcpb = 0.0
        dtcpb = 0.0
        X[i] = [dur, spkts, dpkts, sbytes, dbytes, rate,
                sttl, dttl, sload, dload, sloss, dloss,
                sinpkt, dinpkt, sjit, djit, swin, dwin, stcpb, dtcpb]
    return X


def gen_dos(n):
    X = np.empty((n, N_FEATURES))
    for i in range(n):
        spkts = int(_tn(500, 300, 100))
        dpkts = int(_tn(10, 15, 0))
        sbytes = spkts * _tn(40, 20, 10)
        dbytes = dpkts * _tn(40, 20, 10)
        dur = _tn(3.0, 2.0, 0.5)
        rate = spkts / max(dur, 0.01)
        sttl = int(_tn(64, 10, 32))
        dttl = int(_tn(60, 10, 32))
        sload = sbytes / max(dur, 0.01)
        dload = dbytes / max(dur, 0.01)
        sloss = int(_tn(50, 30, 10))
        dloss = int(_tn(5, 5, 0))
        sinpkt = _tn(1.0, 0.5, 0.1)
        dinpkt = _tn(5.0, 5.0, 0.1)
        sjit = _tn(0.5, 1.0, 0)
        djit = _tn(2.0, 3.0, 0)
        swin = int(_tn(65535, 0, 65535))
        dwin = int(_tn(8192, 4096, 1024))
        stcpb = 0.0
        dtcpb = 0.0
        X[i] = [dur, spkts, dpkts, sbytes, dbytes, rate,
                sttl, dttl, sload, dload, sloss, dloss,
                sinpkt, dinpkt, sjit, djit, swin, dwin, stcpb, dtcpb]
    return X


def generate_data():
    print("  Generating normal traffic  ...")
    Xn = gen_normal(15000)
    yn = np.zeros(len(Xn))

    print("  Generating port-scan anomalies  ...")
    Xs = gen_portscan(8000)
    ys = np.ones(len(Xs))

    print("  Generating DoS anomalies  ...")
    Xd = gen_dos(7000)
    yd = np.ones(len(Xd))

    X = np.vstack([Xn, Xs, Xd])
    y = np.concatenate([yn, ys, yd])

    idx = np.random.permutation(len(y))
    return X[idx], y[idx]


# ─────────────────────────────────────────────────────────────────────────────
# 2. Train
# ─────────────────────────────────────────────────────────────────────────────

def build_pipeline(input_dim):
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
        ("scaler", StandardScaler()),
        ("mlp", mlp),
    ])


def main():
    out_dir = Path("p2v_work/ann_model")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("CP422  --  ANN Intrusion Classifier (synthetic data)")
    print("=" * 60)

    # 1. Generate data
    print("\n[1] Generating synthetic UNSW-NB15-style data ...")
    t0 = time.time()
    X, y = generate_data()
    print("    Total: " + format(len(y), ",") + " samples in "
          + format(time.time() - t0, ".1f") + "s")
    n_pos = int(np.sum(y))
    print("    Normal: " + format(len(y) - n_pos, ",")
          + "  |  Anomaly: " + format(n_pos, ","))

    # 2. Split
    print("\n[2] Train/test split  ...")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print("    Train: " + format(len(y_tr), ",")
          + "  |  Test: " + format(len(y_te), ","))

    # 3. Train
    print("\n[3] Training ANN  [20 -> 64 -> 32 -> 1] ...")
    t1 = time.time()
    pipe = build_pipeline(X_tr.shape[1])
    pipe.fit(X_tr, y_tr)
    print("    Training time: " + format(time.time() - t1, ".1f") + "s")

    mlp = pipe.named_steps["mlp"]
    n_params = sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)
    print("    Parameters: " + format(n_params, ","))

    # 4. Evaluate
    print("\n[4] Test set results:")
    te_prob = pipe.predict_proba(X_te)[:, 1]
    te_pred = (te_prob >= 0.5).astype(int)

    acc  = accuracy_score(y_te, te_pred)
    prec = precision_score(y_te, te_pred, zero_division=0)
    rec  = recall_score(y_te, te_pred, zero_division=0)
    f1   = f1_score(y_te, te_pred, zero_division=0)
    auc  = roc_auc_score(y_te, te_prob)
    tn, fp, fn, tp = confusion_matrix(y_te, te_pred).ravel()

    print("    " + "Metric".ljust(12) + "Value".rjust(8))
    print("    " + "-" * 22)
    for k, v in [("Accuracy", acc), ("Precision", prec),
                 ("Recall", rec), ("F1", f1), ("ROC-AUC", auc)]:
        print("    " + k.ljust(12) + format(v, ">8.4f"))
    print("\n    Confusion: TP=" + str(tp) + "  TN=" + str(tn)
          + "  FP=" + str(fp) + "  FN=" + str(fn))

    # Overfit check
    tr_prob = pipe.predict_proba(X_tr)[:, 1]
    tr_pred = (tr_prob >= 0.5).astype(int)
    tr_acc = accuracy_score(y_tr, tr_pred)
    tr_auc = roc_auc_score(y_tr, tr_prob)
    print("\n    --- Train set (overfit check) ---")
    print("    Accuracy: " + format(tr_acc, ".4f") + "  AUC: "
          + format(tr_auc, ".4f"))

    # 5. CV
    print("\n[5] 5-fold cross-validation AUC ...")
    cv = cross_val_score(pipe, X, y, cv=5, scoring="roc_auc", n_jobs=-1)
    print("    CV AUC = " + format(cv.mean(), ".4f")
          + "  (+/- " + format(cv.std(), ".4f") + ")")

    # 6. Classification report
    print("\n[6] Classification report:")
    print(classification_report(y_te, te_pred, target_names=["Normal", "Attack"]))

    # 7. Export
    print("\n[7] Saving model to " + str(out_dir) + " ...")

    model_path = out_dir / "ann_model.joblib"
    joblib.dump(pipe, model_path, compress=3)
    print("  Model:  " + str(model_path) + " ("
          + format(model_path.stat().st_size, ",") + " bytes)")

    (out_dir / "feature_names.json").write_text(json.dumps(FEATURE_NAMES))
    print("  Features: " + str(out_dir / "feature_names.json"))

    scaler = pipe.named_steps["scaler"]
    (out_dir / "scaler_stats.json").write_text(
        json.dumps({"mean": scaler.mean_.tolist(),
                     "std": scaler.scale_.tolist()})
    )
    print("  Scaler:  " + str(out_dir / "scaler_stats.json"))

    pred_df = pd.DataFrame(X_te, columns=FEATURE_NAMES)
    pred_df["true_label"] = y_te
    pred_df["predicted"] = te_pred
    pred_df["prob_anomaly"] = np.round(te_prob, 6)
    pred_df.to_csv(out_dir / "test_predictions.csv", index=False)
    print("  Predictions: " + str(out_dir / "test_predictions.csv"))

    metrics = {
        "accuracy": acc, "precision": prec, "recall": rec,
        "f1": f1, "auc": auc, "tp": int(tp), "tn": int(tn),
        "fp": int(fp), "fn": int(fn),
        "train_accuracy": tr_acc, "train_auc": tr_auc,
        "cv_auc_mean": float(cv.mean()), "cv_auc_std": float(cv.std()),
    }
    (out_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("  Metrics: " + str(out_dir / "test_metrics.json"))

    print("\n  Total time: " + format(time.time() - t0, ".1f") + "s")
    print("=" * 60)
    print("Done. Model saved to: " + str(out_dir))
    print("=" * 60)


if __name__ == "__main__":
    main()
