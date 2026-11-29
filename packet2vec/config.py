"""Loads packet2vec_config.yml and fills in defaults (the original's config keys are kept)."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "working": "p2v_work/output",
    "train_data": "p2v_work/pcaps_train",
    "test_data": "p2v_work/pcaps_test",
    # Ground truth for labels: kind = unsw | darpa | none; path = file, directory, or comma-separated list.
    "labels": {"kind": "unsw", "path": "p2v_work/labels"},
    # Existing working dir whose embeddings_model/ should be continued instead of starting fresh (original `embeddings`).
    "embeddings": None,
    "options": {"threads": 10, "debug": False},
    "hyper": {
        "ngram": 2,
        "vocab_size": 50000,
        "embedding_size": 128,
        "batch_size": 128,
        "skip_window": 1,
        "num_skips": 2,
        "num_negative": 64,
        "num_steps": 100001,
        "learning_rate": 1.0,
        "seed": 42,
    },
    "classifiers": ["rfc", "gnb"],
    "rfc_estimators": 10,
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
    return cfg


def working(cfg: dict) -> Path:
    return Path(cfg["working"])
