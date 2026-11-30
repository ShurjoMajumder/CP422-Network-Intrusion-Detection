"""Test phase: score the held-out test packets with a trained MLlib classifier and write a report.

Scoring runs in Spark; only (pcap, label, attack_cat, score) per packet comes back to the driver for the report,
the precision/recall table and the best-F1 threshold (same outputs as the original's test.py, per classifier).
"""
from __future__ import annotations

import json
from collections import defaultdict

import joblib
import numpy as np
from sklearn.metrics import (auc, average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             roc_auc_score)

from packet2vec.common import ensure_dir
from packet2vec.plot import plot


def with_score(predictions):
    """Adds `score`: the model's probability of class 1 (malicious)."""
    from pyspark.ml.functions import vector_to_array
    from pyspark.sql import functions as F

    return predictions.withColumn("score", vector_to_array(F.col("probability"))[1])


class SparkScorer:
    """Scores feature matrices with a Spark model (used by streaming, one micro-batch at a time)."""

    def __init__(self, model):
        from packet2vec.spark import get_spark

        self.model = model
        self.spark = get_spark()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        import pandas as pd
        from pyspark.ml.functions import array_to_vector

        if len(x) == 0:
            return np.zeros(0)
        if hasattr(self.model, "predict_proba_numpy"):  # models that can score locally skip the Spark round trip
            return self.model.predict_proba_numpy(x)
        pdf = pd.DataFrame({"i": np.arange(len(x)), "f": list(np.asarray(x, dtype=np.float64))})
        df = self.spark.createDataFrame(pdf).select("i", array_to_vector("f").alias("features"))
        out = with_score(self.model.transform(df)).select("i", "score").toPandas().sort_values("i")
        return out["score"].to_numpy()


def pr_table(y_true: np.ndarray, y_score: np.ndarray, points: int = 200) -> list[dict]:
    """Down-sampled precision/recall curve, used later to choose a decision threshold."""
    if y_true.sum() == 0:
        return []
    p, r, t = precision_recall_curve(y_true, y_score)
    idx = np.unique(np.linspace(0, len(t) - 1, min(points, len(t))).astype(int))
    return [{"precision": float(p[i]), "recall": float(r[i]), "threshold": float(t[i])} for i in idx]


def best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    if y_true.sum() == 0:
        return 0.5, 0.0
    p, r, t = precision_recall_curve(y_true, y_score)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    i = int(np.argmax(f1))
    return float(t[i]), float(f1[i])


def _metrics(y: np.ndarray, s: np.ndarray, threshold: float) -> dict:
    pred = (s >= threshold).astype(int)
    m = {"packets": int(len(y)), "malicious": int(y.sum()),
         "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
         "f1": float(f1_score(y, pred, zero_division=0))}
    if 0 < y.sum() < len(y):
        p, r, _ = precision_recall_curve(y, s)
        m.update(roc_auc=float(roc_auc_score(y, s)), pr_auc=float(auc(r, p)),
                 average_precision=float(average_precision_score(y, s)))
    return m


def test_classifier(cfg: dict, model, name: str) -> dict:
    from packet2vec.pcaps import features

    test = features.read(cfg, "test")
    pdf = with_score(model.transform(test)).select("pcap", "label", "attack_cat", "score").toPandas()
    if pdf.empty:
        raise RuntimeError("no test packets; check test_data and the tokens phase")
    y_true = pdf["label"].to_numpy().astype(int)
    y_score = pdf["score"].to_numpy().astype(float)
    per_file = {str(f): _metrics(g["label"].to_numpy().astype(int), g["score"].to_numpy().astype(float), 0.5)
                for f, g in pdf.groupby("pcap", sort=True)}
    threshold, best_f1 = best_f1_threshold(y_true, y_score)
    recall_by_cat = defaultdict(lambda: [0, 0])
    for cat, yt, ys in zip(pdf["attack_cat"], y_true, y_score):
        if yt == 1:
            recall_by_cat[cat][0] += 1
            recall_by_cat[cat][1] += int(ys >= threshold)
    result = {
        "classifier": name,
        "model_type": getattr(model, "MODEL_TYPE", None) or (
            "P2VGaussianNBModel" if type(model).__name__ == "GaussianNBModel" else type(model).__name__),
        "overall_at_0.5": _metrics(y_true, y_score, 0.5),
        "best_f1_threshold": threshold,
        "best_f1": best_f1,
        "overall_at_best_f1": _metrics(y_true, y_score, threshold),
        "recall_by_attack_cat": {c: {"packets": n, "detected": d, "recall": d / n} for c, (n, d) in
                                 sorted(recall_by_cat.items())},
        "pr_table": pr_table(y_true, y_score),
        "per_file": per_file,
    }
    out = ensure_dir(cfg["working"])
    (out / f"{name}_metrics.json").write_text(json.dumps(result, indent=2))
    (out / f"{name}_test_report.txt").write_text(_report(result))
    joblib.dump(y_true, out / f"{name}_y_true.joblib")
    joblib.dump(y_score, out / f"{name}_y_score.joblib")
    if 0 < y_true.sum() < len(y_true):
        plot.plot_roc(y_true, y_score, ensure_dir(out / "plots") / f"{name}_roc.png", name)
        plot.plot_pr(y_true, y_score, out / "plots" / f"{name}_pr.png", name)
    print(_report(result), flush=True)
    return result


def _report(r: dict) -> str:
    o, b = r["overall_at_0.5"], r["overall_at_best_f1"]
    lines = [f"== {r['classifier']} ({r.get('model_type', '')}) ==",
             f"packets {o['packets']}, malicious {o['malicious']}",
             f"ROC AUC {o.get('roc_auc', float('nan')):.4f}   PR AUC {o.get('pr_auc', float('nan')):.4f}   "
             f"AP {o.get('average_precision', float('nan')):.4f}",
             f"threshold 0.5: F1 {o['f1']:.4f}  confusion [[TN FP] [FN TP]] = {o['confusion_matrix']}",
             f"threshold {r['best_f1_threshold']:.4g} (best F1): F1 {b['f1']:.4f}  confusion = {b['confusion_matrix']}",
             "recall by attack category (best-F1 threshold):"]
    for c, v in r["recall_by_attack_cat"].items():
        lines.append(f"  {c:<20} {v['detected']:>8}/{v['packets']:<8} {v['recall']:.3f}")
    lines.append("per file (threshold 0.5):")
    for f, m in r["per_file"].items():
        lines.append(f"  {f:<24} packets {m['packets']:>9}  malicious {m['malicious']:>7}  "
                     f"ROC {m.get('roc_auc', float('nan')):.3f}  PR {m.get('pr_auc', float('nan')):.3f}  "
                     f"F1 {m['f1']:.3f}")
    return "\n".join(lines) + "\n"
