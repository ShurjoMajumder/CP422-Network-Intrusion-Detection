"""Writes tokenized packets as Parquet tables for Spark (one file per pcap), straight from the Java tokenizer.

<spark_dir>/packets/split=<train|test>/<stem>.parquet, one row per packet:
  pcap, pkt_idx, ts (seconds, float), src_ip, dst_ip (uint32 as int64), sport, dport, proto, frame_len,
  n_tokens, label (0/1), attack_cat, tokens (list<int32> of dictionary ids)

Java hands over CHUNK_PACKETS packets at a time as primitive arrays; each chunk becomes one Parquet row group,
so neither memory nor local disk grows with the pcap's size.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from packet2vec import parallelpcap as pp
from packet2vec.common import ensure_dir, natural_keys, remove_path

CHUNK_PACKETS = 100_000

SCHEMA = pa.schema([("pcap", pa.string()), ("pkt_idx", pa.int64()), ("ts", pa.float64()),
                    ("src_ip", pa.int64()), ("dst_ip", pa.int64()), ("sport", pa.int32()),
                    ("dport", pa.int32()), ("proto", pa.int32()), ("frame_len", pa.int32()),
                    ("n_tokens", pa.int32()), ("label", pa.int32()), ("attack_cat", pa.string()),
                    ("tokens", pa.large_list(pa.int32()))])


def pcap_files(directory) -> list[Path]:
    """Files in `directory` (following symlinks), in natural order; the Java reader skips non-pcaps itself."""
    d = Path(directory)
    if not d.is_dir():
        return []
    files = [p for p in d.iterdir() if p.is_file() and not p.name.startswith(".")]
    return sorted(files, key=lambda p: natural_keys(p.name))


def _batch(stem: str, c: pp.TokenChunk, names: list[str]) -> pa.RecordBatch:
    offsets = np.zeros(c.size + 1, dtype=np.int64)
    np.cumsum(c.lengths, out=offsets[1:])
    cats = pa.array(names, pa.string()).take(pa.array(c.attack_codes))
    return pa.record_batch([
        pa.array([stem] * c.size, pa.string()),
        pa.array(np.arange(c.first_index, c.first_index + c.size, dtype=np.int64)),
        pa.array(c.ts_sec + c.ts_usec / 1e6),
        pa.array(c.src_ip),
        pa.array(c.dst_ip),
        pa.array(c.src_port),
        pa.array(c.dst_port),
        pa.array(c.proto),
        pa.array(c.frame_len),
        pa.array(c.lengths),
        pa.array(c.labels),
        cats,
        pa.LargeListArray.from_arrays(pa.array(offsets), pa.array(c.ids)),
    ], schema=SCHEMA)


def write_pcap(tok: pp.PacketTokenizer, pcap: Path, out: Path) -> tuple[int, int]:
    """Tokenizes one pcap into `out`; returns (packets, malicious packets)."""
    tok.open(str(pcap))
    n = mal = 0
    try:
        with pq.ParquetWriter(out, SCHEMA, compression="zstd") as w:
            while True:
                c = tok.next_chunk(CHUNK_PACKETS)
                if c.size == 0:
                    break
                w.write_batch(_batch(pcap.stem, c, tok.category_names()))
                n += c.size
                mal += int(c.labels.sum())
    finally:
        tok.close()
    return n, mal


def export(cfg: dict, dict_path: str) -> None:
    from packet2vec.config import spark_path

    tok = pp.PacketTokenizer(dict_path, cfg["labels"])
    for split, src in (("train", cfg["train_data"]), ("test", cfg.get("test_data"))):
        files = pcap_files(src) if src else []
        if not files:
            continue
        out_dir = ensure_dir(spark_path(cfg, "packets", f"split={split}"))
        for old in out_dir.glob("*.parquet"):
            remove_path(old)
        for pcap in files:
            try:
                n, mal = write_pcap(tok, pcap, out_dir / f"{pcap.stem}.parquet")
            except Exception as e:  # e.g. a non-pcap file in the folder
                remove_path(out_dir / f"{pcap.stem}.parquet")
                print(f"[packets] skipping {pcap.name}: {e}", flush=True)
                continue
            print(f"[packets] {split}/{pcap.stem}: {n} packets, {mal} malicious", flush=True)
