"""Classifier phase (paper Algorithm 5): RandomForest with warm_start, GaussianNB with partial_fit."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB

from packet2vec.common import ensure_dir, sorted_files
from packet2vec.pcaps.features import read_feature_file


def _feature_files(data) -> list[Path]:
    files = sorted_files(Path(data) / "features", suffix="_features.h5")
    if not files:
        raise FileNotFoundError(f"no feature files in {Path(data) / 'features'}; run features first")
    return files


def randomForestClassifier(data, output_dir, n_estimators: int = 10, n_jobs: int = 1, seed: int = 42) -> Path:
    """Adds `n_estimators` trees per feature file that has malicious packets; files without any are skipped."""
    rfc = RandomForestClassifier(warm_start=True, n_estimators=n_estimators, n_jobs=n_jobs, random_state=seed)
    fitted = 0
    for f in _feature_files(data):
        x, y = read_feature_file(f)
        if not np.any(y == 1):
            print(f"[rfc] skipping {f.name}: no malicious packets", flush=True)
            continue
        if fitted:
            rfc.n_estimators += n_estimators
        rfc.fit(x, y)
        fitted += 1
        print(f"[rfc] {f.name}: {len(y)} packets, {rfc.n_estimators} trees", flush=True)
    if not fitted:
        raise RuntimeError("no training file contains malicious packets; cannot train the random forest")
    path = ensure_dir(Path(output_dir) / "classifiers") / "rfc.joblib"
    joblib.dump(rfc, path)
    return path


def naiveBayesClassifier(data, output_dir) -> Path:
    """GaussianNB: fit on the first file with malicious packets, then partial_fit on all the others."""
    files = _feature_files(data)
    start = None
    for i, f in enumerate(files):
        _, y = read_feature_file(f)
        if np.any(y == 1):
            start = i
            break
    if start is None:
        raise RuntimeError("no training file contains malicious packets; cannot train naive Bayes")
    gnb = GaussianNB()
    x, y = read_feature_file(files[start])
    gnb.partial_fit(x, y, classes=np.array([0, 1]))
    for i, f in enumerate(files):
        if i != start:
            x, y = read_feature_file(f)
            gnb.partial_fit(x, y)
    print(f"[gnb] trained on {len(files)} files", flush=True)
    path = ensure_dir(Path(output_dir) / "classifiers") / "gnb.joblib"
    joblib.dump(gnb, path)
    return path


TRAINERS = {"rfc": randomForestClassifier, "gnb": naiveBayesClassifier}
