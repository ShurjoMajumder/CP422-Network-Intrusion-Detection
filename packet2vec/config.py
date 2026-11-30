"""Loads packet2vec_config.yml and fills in defaults (the original's config keys are kept where they still apply)."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "working": "p2v_work/output",       # Java outputs (dictionary, token files), reports and plots
    "spark_dir": None,                  # Parquet tables and Spark models; default <working>/spark. Must be readable
                                        # by Spark: on Databricks serverless a /Volumes path, not the driver's /tmp
    "train_data": "p2v_work/pcaps_train",
    "test_data": "p2v_work/pcaps_test",
    # Ground truth for labels: kind = unsw | darpa | none; path = file, directory, or comma-separated list.
    "labels": {"kind": "unsw", "path": "p2v_work/labels"},
    "options": {"threads": 10, "debug": False},
    "hyper": {
        "ngram": 2,
        "vocab_size": 50000,
        "embedding_size": 128,          # Word2Vec vectorSize
        "skip_window": 1,               # Word2Vec windowSize (the paper's skip window)
        "min_count": 1,                 # the dictionary already keeps only the top vocab_size n-grams
        "max_iter": 1,
        "step_size": 0.025,
        "w2v_partitions": 1,            # more partitions train faster but less accurately
        "w2v_sample": 1.0,              # fraction of training packets used to fit Word2Vec
        "max_sentence_length": 1500,
        "seed": 42,
    },
    "classifiers": ["rfc", "gnb"],      # rfc | gnb | lr | mlp
    # Extra Spark ML parameters per classifier, passed straight to the estimator.
    "classifier_params": {
        "rfc": {"numTrees": 50, "maxDepth": 10},
        "gnb": {},
        "lr": {"maxIter": 50},
        "mlp": {"hidden_layers": [64], "maxIter": 100},
    },
    "class_weight": "none",             # none | balanced (weights packets inversely to class frequency)
    "model": {
        "path": "models/packet2vec",   # bundle to load (stream) or create
        "startup": "auto",             # load | train | auto
        "classifier": "rfc",           # which classifier in the bundle to use
        "save_to": None,               # write a bundle after `run` / `classifiers`
        "threshold": "best_f1",        # best_f1 | recall:<r> | <number>
    },
    "stream": {
        "batch_packets": 4096,
        "batch_millis": 500,
        "window_seconds": 10,
        "sinks": ["console"],          # console | jsonl | sqlite
        "jsonl_path": "alerts.jsonl",
        "sqlite_path": "ids_triage.db",
        "status_seconds": 10,
    },
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load(path: str | None) -> dict:
    data = {}
    if path:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    cfg = _merge(DEFAULTS, data)
    h = cfg["hyper"]
    if isinstance(h["ngram"], int):
        h["ngram"] = [h["ngram"]]
    h["ngram"] = [int(n) for n in h["ngram"]]
    cfg["classifiers"] = list(cfg.get("classifiers") or [])
    if not cfg.get("spark_dir"):
        cfg["spark_dir"] = str(Path(cfg["working"]) / "spark")
    return cfg


def working(cfg: dict) -> Path:
    return Path(cfg["working"])


def spark_path(cfg: dict, *parts: str) -> str:
    """A path under spark_dir, as a string Spark accepts."""
    return "/".join([str(cfg["spark_dir"]).rstrip("/\\").replace("\\", "/"), *parts])
