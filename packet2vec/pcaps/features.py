"""Features phase (paper Algorithm 4): per-packet mean embeddings and labels, written to HDF5."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from packet2vec import parallelpcap as pp
from packet2vec.common import ensure_dir, sorted_files

TOKEN_PREFIX = "intVectorVector_"


def embeddings_path(data_dir) -> Path:
    return Path(data_dir) / "embeddings_model" / "embeddings.npy"


def load_features(data_dir) -> np.ndarray:
    """Normalised embeddings [vocab_size, embedding_size] saved by the embeddings phase."""
    p = embeddings_path(data_dir)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found; run the embeddings phase first")
    return np.load(p).astype(np.float32)


def finalize_feature_vectors(output_dir, data_dir, labels: dict, num_threads: int = 1, debug: bool = False) -> None:
    """For every intVectorVector file: X = generateX(tokens), y = generateY(pcaps/<stem>.bin) -> features/<stem>_features.h5."""
    pp.setParallelPcapThreads(num_threads)
    p2v = pp.Packet2Vec(load_features(data_dir), labels, debug)
    out = ensure_dir(Path(output_dir) / "features")
    for tok in sorted_files(Path(data_dir) / "intVectorVector", prefix=TOKEN_PREFIX, suffix=".bin"):
        stem = tok.name[len(TOKEN_PREFIX):-len(".bin")]
        x = p2v.generateX(str(tok))
        y = p2v.generateY(str(Path(data_dir) / "pcaps" / f"{stem}.bin"))
        if len(x) != len(y):
            raise RuntimeError(f"{stem}: {len(x)} feature rows but {len(y)} labels")
        with h5py.File(out / f"{stem}_features.h5", "w") as f:
            f.create_dataset("vectors", data=x, compression="gzip", compression_opts=1)
            f.create_dataset("labels", data=y)
        print(f"[features] {stem}: {len(y)} packets, {int(y.sum())} malicious", flush=True)


def read_feature_file(path) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as f:
        return f["vectors"][:], f["labels"][:]
