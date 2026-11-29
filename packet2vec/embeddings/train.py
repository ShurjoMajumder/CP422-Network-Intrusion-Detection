"""Embeddings phase (paper Algorithm 3): word2vec trained file by file over the intVector files."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from packet2vec.common import sorted_files

PREFIX = "intVector_"
HYPER_KEYS = ("embedding_size", "batch_size", "num_skips", "skip_window", "num_negative", "num_steps",
              "learning_rate", "seed")


def read_data(path) -> np.ndarray:
    """intVector file: flat little-endian int64 token ids (memory-mapped, so large files are fine)."""
    if Path(path).stat().st_size == 0:
        return np.zeros(0, dtype="<i8")
    return np.memmap(path, dtype="<i8", mode="r")


def _hyper(hyper: dict) -> dict:
    return {k: hyper[k] for k in HYPER_KEYS if k in hyper}


def _save(out_dir: Path, embeddings: np.ndarray, vocab_size: int, hyper: dict, files: list[str]) -> np.ndarray:
    np.save(out_dir / "embeddings.npy", embeddings.astype(np.float32))
    (out_dir / "embeddings_meta.json").write_text(json.dumps(
        {"vocab_size": vocab_size, **_hyper(hyper), "trained_on": files}, indent=2))
    return embeddings


def _loop(output_dir, data_dir, vocab_size: int, hyper: dict, load_dir=None) -> np.ndarray:
    from packet2vec.embeddings import word2vec as w2v  # imports TensorFlow only when needed

    out_dir = Path(output_dir) / "embeddings_model"
    files = sorted_files(Path(data_dir) / "intVector", prefix=PREFIX, suffix=".bin")
    if not files:
        raise FileNotFoundError(f"no intVector files in {Path(data_dir) / 'intVector'}; run tokens first")
    span = 2 * hyper.get("skip_window", 1) + 1
    embeddings = None
    restore = Path(load_dir) / "embeddings_model" if load_dir else None
    used = []
    for f in files:
        tokens = read_data(f)
        if len(tokens) < span:
            print(f"[embeddings] skipping {f.name}: only {len(tokens)} tokens", flush=True)
            continue
        print(f"[embeddings] {f.name}: {len(tokens)} tokens", flush=True)
        embeddings = w2v.train(tokens, out_dir, vocab_size, restore_dir=restore, **_hyper(hyper))
        restore = out_dir
        used.append(f.name)
    if embeddings is None:
        raise RuntimeError("no intVector file had enough tokens to train on")
    return _save(out_dir, embeddings, vocab_size, hyper, used)


def create(output_dir, data_dir, vocab_size: int, hyper: dict) -> np.ndarray:
    return _loop(output_dir, data_dir, vocab_size, hyper)


def update(output_dir, load_dir, data_dir, vocab_size: int, hyper: dict) -> np.ndarray:
    return _loop(output_dir, data_dir, vocab_size, hyper, load_dir=load_dir)
