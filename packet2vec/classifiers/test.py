"""Test phase: classify raw test pcaps with a trained classifier and write a report (port of classifiers/test.py)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (auc, average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             roc_auc_score)

from packet2vec import parallelpcap as pp
from packet2vec.common import ensure_dir, sorted_files
from packet2vec.pcaps.features import load_features
from packet2vec.plot import plot


def scores(clf, x: np.ndarray) -> np.ndarray:
    """Probability of the malicious class (0 if the classifier never saw it)."""
    proba = clf.predict_proba(x)
    classes = list(clf.classes_)
    return proba[:, classes.index(1)] if 1 in classes else np.zeros(len(x))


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


def test_classifier(output_dir, data_dir, test_data, classifier, labels: dict, ngram, num_threads: int = 1,
                    name: str | None = None, debug: bool = False) -> dict:
    name = name or Path(classifier).stem
    pp.setParallelPcapThreads(num_threads)
    clf = joblib.load(classifier)
    tester = pp.TestPcap(str(Path(data_dir) / "dict" / "dictionary.bin"), load_features(data_dir), list(ngram),
                         labels, debug)
    all_y, all_s, all_cat, per_file = [], [], [], {}
    for f in sorted_files(test_data):
        try:
            x = tester.featureVector(str(f))
        except Exception as e:  # non-pcap files in the test folder, etc.
            print(f"[test] skipping {f.name}: {e}", flush=True)
            continue
        y = tester.labelVector()
        s = scores(clf, x) if len(x) else np.zeros(0)
        per_file[f.name] = _metrics(y, s, 0.5)
        all_y.append(y)
        all_s.append(s)
        all_cat.extend(tester.categoryVector())
        print(f"[test] {name} {f.name}: {len(y)} packets, {int(y.sum())} malicious", flush=True)
    if not all_y:
        raise RuntimeError(f"no test pcaps could be read from {test_data}")
    y_true = np.concatenate(all_y)
    y_score = np.concatenate(all_s)
    threshold, best_f1 = best_f1_threshold(y_true, y_score)
    overall = _metrics(y_true, y_score, 0.5)
    at_best = _metrics(y_true, y_score, threshold)
    recall_by_cat = defaultdict(lambda: [0, 0])
    for cat, yt, ys in zip(all_cat, y_true, y_score):
        if yt == 1:
            recall_by_cat[cat][0] += 1
            recall_by_cat[cat][1] += int(ys >= threshold)
    result = {
        "classifier": name,
        "overall_at_0.5": overall,
        "best_f1_threshold": threshold,
        "best_f1": best_f1,
        "overall_at_best_f1": at_best,
        "recall_by_attack_cat": {c: {"packets": n, "detected": d, "recall": d / n} for c, (n, d) in
                                 sorted(recall_by_cat.items())},
        "pr_table": pr_table(y_true, y_score),
        "per_file": per_file,
    }
    out = ensure_dir(output_dir)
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
    lines = [f"== {r['classifier']} ==",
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
