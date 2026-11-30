"""Features phase (paper Algorithm 4): Word2VecModel.transform averages each packet's n-gram vectors (Eq. 1).

Writes <spark_dir>/features/split=<train|test>/ with the packet's ids, label, attack_cat, n_tokens and `features`.
Packets with no n-grams get a zero vector.
"""
from __future__ import annotations

from packet2vec.config import spark_path

KEEP = ["pcap", "pkt_idx", "ts", "src_ip", "dst_ip", "sport", "dport", "proto", "frame_len", "n_tokens", "label",
        "attack_cat"]


def finalize_feature_vectors(cfg: dict) -> None:
    from packet2vec.embeddings import train as w2v
    from packet2vec.spark import get_spark

    spark = get_spark()
    model = w2v.load(cfg)
    packets = spark.read.parquet(spark_path(cfg, "packets"))
    out = model.transform(w2v.sentences(packets)).select(*KEEP, "features", "split")
    from pyspark.sql import functions as F

    out.write.mode("overwrite").partitionBy("split").parquet(spark_path(cfg, "features"))
    summary = spark.read.parquet(spark_path(cfg, "features")).groupBy("split").agg(
        F.count("*").alias("n"), F.sum("label").alias("malicious"))
    for r in summary.collect():
        print(f"[features] {r['split']}: {r['n']} packets, {r['malicious']} malicious", flush=True)


def read(cfg: dict, split: str):
    from packet2vec.spark import get_spark

    return get_spark().read.parquet(spark_path(cfg, "features")).where(f"split = '{split}'")
