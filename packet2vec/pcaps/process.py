"""Tokens phase (paper Algorithms 1 and 2), run by the Java ReadPcap."""
from __future__ import annotations

from packet2vec import parallelpcap as pp
from packet2vec.common import check_path


def main(pcap_path, output_dir, num_threads: int = 1, ngram=(2,), vocab_size: int = 50000,
         debug: bool = False) -> None:
    check_path(pcap_path)
    pp.setParallelPcapThreads(num_threads)
    pp.ReadPcap(str(pcap_path), list(ngram), vocab_size, str(output_dir), debug)
