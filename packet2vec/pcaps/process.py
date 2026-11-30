"""Tokens phase (paper Algorithms 1 and 2) in Java, then the packet tables Spark reads.

Train pcaps build the dictionary (working/dict, working/{intVector,intVectorVector,lengths,pcaps});
test pcaps are tokenized with that dictionary into working/test/. Both are then written as Parquet under
<spark_dir>/packets/split=train|test/.
"""
from __future__ import annotations

from pathlib import Path

from packet2vec import parallelpcap as pp
from packet2vec.common import check_path


def main(cfg: dict) -> None:
    from packet2vec.pcaps import packets

    h = cfg["hyper"]
    working = Path(cfg["working"])
    debug = cfg["options"]["debug"]
    check_path(cfg["train_data"])
    pp.setParallelPcapThreads(cfg["options"]["threads"])
    pp.ReadPcap(str(cfg["train_data"]), list(h["ngram"]), h["vocab_size"], str(working), debug)
    if cfg.get("test_data") and Path(cfg["test_data"]).exists():
        pp.translateDirectory(str(working / "dict" / "dictionary.bin"), str(cfg["test_data"]),
                              str(working / "test"), debug)
    packets.export(cfg)
