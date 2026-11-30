"""Embeddings phase (paper Algorithm 3) with Spark MLlib Word2Vec instead of the original's TensorFlow NCE model.

Each packet's dictionary ids are one sentence. MLlib's skip-gram uses hierarchical softmax rather than NCE, but
trains in parallel over all training packets at once instead of file by file.

Writes <spark_dir>/models/word2vec (the Spark model) and working/embeddings_model/embeddings.npy, a
[vocab_size, embedding_size] matrix indexed by dictionary id (rows of ids Word2Vec never saw are zero), which the
Java streaming featurizer uses. The vectors are not normalised, so the Java mean matches Word2VecModel.transform.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from packet2vec.common import ensure_dir
from packet2vec.config import spark_path

HYPER_KEYS = ("embedding_size", "skip_window", "min_count", "max_iter", "step_size", "w2v_partitions",
              "w2v_sample", "max_sentence_length", "seed")


def sentences(df):
    """Adds `sentence`: the token ids as strings, which is what MLlib Word2Vec takes."""
    from pyspark.sql import functions as F

    return df.withColumn("sentence", F.transform("tokens", lambda t: t.cast("string")))


def model_path(cfg: dict) -> str:
    return spark_path(cfg, "models", "word2vec")


def embeddings_file(cfg: dict) -> Path:
    return Path(cfg["working"]) / "embeddings_model" / "embeddings.npy"


def export_matrix(model, vocab_size: int, dim: int) -> np.ndarray:
    from pyspark.ml.functions import vector_to_array

    pdf = model.getVectors().select("word", vector_to_array("vector").alias("v")).toPandas()
    m = np.zeros((vocab_size, dim), dtype=np.float32)
    if len(pdf):
        ids = pdf["word"].astype(int).to_numpy()
        keep = (ids >= 0) & (ids < vocab_size)
        m[ids[keep]] = np.stack(pdf["v"].to_numpy()[keep]).astype(np.float32)
    return m


def create(cfg: dict):
    from pyspark.ml.feature import Word2Vec

    from packet2vec.spark import get_spark

    h = cfg["hyper"]
    spark = get_spark()
    train = spark.read.parquet(spark_path(cfg, "packets")).where("split = 'train' AND n_tokens > 0")
    if float(h["w2v_sample"]) < 1.0:
        train = train.sample(fraction=float(h["w2v_sample"]), seed=int(h["seed"]))
    w2v = Word2Vec(vectorSize=int(h["embedding_size"]), windowSize=int(h["skip_window"]),
                   minCount=int(h["min_count"]), maxIter=int(h["max_iter"]), stepSize=float(h["step_size"]),
                   numPartitions=int(h["w2v_partitions"]), maxSentenceLength=int(h["max_sentence_length"]),
                   seed=int(h["seed"]), inputCol="sentence", outputCol="features")
    model = w2v.fit(sentences(train).select("sentence"))
    model.write().overwrite().save(model_path(cfg))
    matrix = export_matrix(model, int(h["vocab_size"]), int(h["embedding_size"]))
    out = ensure_dir(embeddings_file(cfg).parent)
    np.save(out / "embeddings.npy", matrix)
    (out / "embeddings_meta.json").write_text(json.dumps(
        {"vocab_size": int(h["vocab_size"]), "words": int((np.abs(matrix).sum(axis=1) > 0).sum()),
         **{k: h[k] for k in HYPER_KEYS}}, indent=2))
    print(f"[embeddings] Word2Vec: {int((np.abs(matrix).sum(axis=1) > 0).sum())} words x {matrix.shape[1]} dims",
          flush=True)
    return model


def load(cfg: dict):
    from pyspark.ml.feature import Word2VecModel

    return Word2VecModel.load(model_path(cfg))
