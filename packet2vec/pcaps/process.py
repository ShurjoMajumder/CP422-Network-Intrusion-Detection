"""Tokens phase (paper Algorithms 1 and 2) in Java, written straight to the packet tables Spark reads.

1. The training pcaps build the dictionary (working/dict/dictionary.bin).
2. Every training and test pcap is tokenized with it in memory, chunk by chunk, and written as Parquet under
   <spark_dir>/packets/split=train|test/. No intermediate token files are written to local disk.
"""
from __future__ import annotations

from pathlib import Path

from packet2vec import parallelpcap as pp
from packet2vec.common import check_path, ensure_dir


def dictionary_path(cfg: dict) -> Path:
    return Path(cfg["working"]) / "dict" / "dictionary.bin"


def main(cfg: dict) -> None:
    from packet2vec.pcaps import packets

    h = cfg["hyper"]
    check_path(cfg["train_data"])
    pp.setParallelPcapThreads(cfg["options"]["threads"])
    ensure_dir(dictionary_path(cfg).parent)
    pp.buildDictionary(str(cfg["train_data"]), list(h["ngram"]), h["vocab_size"], str(dictionary_path(cfg)),
                       cfg["options"]["debug"])
    packets.export(cfg, str(dictionary_path(cfg)))
