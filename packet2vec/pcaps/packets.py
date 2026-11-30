"""Writes the Java token and packet-info files as Parquet tables for Spark (one file per pcap).

<spark_dir>/packets/split=<train|test>/<stem>.parquet, one row per packet:
  pcap, pkt_idx, ts (seconds, float), src_ip, dst_ip (uint32 as int64), sport, dport, proto, frame_len,
  n_tokens, label (0/1), attack_cat, tokens (list<int32> of dictionary ids)

Built with numpy + pyarrow straight from the binary files, without a per-packet Python loop, and written in
row groups so a large pcap is never held in memory at once.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from packet2vec import parallelpcap as pp
from packet2vec.common import ensure_dir, natural_keys

INFO_DTYPE = np.dtype([("ts_sec", "<i8"), ("ts_usec", "<i4"), ("src", "<u4"), ("dst", "<u4"),
                       ("sport", "<i4"), ("dport", "<i4"), ("proto_len", "<i4")])
ROWS_PER_GROUP = 250_000


def read_info(path) -> np.ndarray:
    """pcaps/<stem>.bin: 'P2VI', int version, int count, then 32-byte records (see Java TokenFiles)."""
    with open(path, "rb") as f:
        head = f.read(12)
        if head[:4] != b"P2VI":
            raise ValueError(f"{path} is not a packet-info file")
        n = int.from_bytes(head[8:12], "little")
        return np.fromfile(f, dtype=INFO_DTYPE, count=n)


def _stems(split_dir: Path) -> list[str]:
    d = split_dir / "pcaps"
    if not d.is_dir():
        return []
    return sorted((p.stem for p in d.glob("*.bin")), key=natural_keys)


def _write_pcap(split_dir: Path, stem: str, labels: np.ndarray, codes: np.ndarray, names: list[str],
                out: Path) -> int:
    info = read_info(split_dir / "pcaps" / f"{stem}.bin")
    lengths = np.fromfile(split_dir / "lengths" / f"lengths_{stem}.bin", dtype="<i4")
    flat_path = split_dir / "intVector" / f"intVector_{stem}.bin"
    flat = np.memmap(flat_path, dtype="<i8", mode="r") if flat_path.stat().st_size else np.zeros(0, "<i8")
    n = len(info)
    if not (len(lengths) == len(labels) == len(codes) == n):
        raise RuntimeError(f"{stem}: {n} packets but {len(lengths)} lengths / {len(labels)} labels")
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    if offsets[-1] != len(flat):
        raise RuntimeError(f"{stem}: lengths sum to {offsets[-1]} tokens but intVector has {len(flat)}")
    cats = pa.array(names, pa.string())
    schema = pa.schema([("pcap", pa.string()), ("pkt_idx", pa.int64()), ("ts", pa.float64()),
                        ("src_ip", pa.int64()), ("dst_ip", pa.int64()), ("sport", pa.int32()),
                        ("dport", pa.int32()), ("proto", pa.int32()), ("frame_len", pa.int32()),
                        ("n_tokens", pa.int32()), ("label", pa.int32()), ("attack_cat", pa.string()),
                        ("tokens", pa.large_list(pa.int32()))])
    with pq.ParquetWriter(out, schema, compression="zstd") as w:
        for a in range(0, max(n, 1), ROWS_PER_GROUP):
            b = min(n, a + ROWS_PER_GROUP)
            if a >= b:
                break
            rec = info[a:b]
            tok_off = offsets[a:b + 1]
            values = np.asarray(flat[tok_off[0]:tok_off[-1]], dtype=np.int32)
            tokens = pa.LargeListArray.from_arrays(pa.array(tok_off - tok_off[0], pa.int64()), pa.array(values))
            batch = pa.record_batch([
                pa.array(np.full(b - a, stem, dtype=object), pa.string()),
                pa.array(np.arange(a, b, dtype=np.int64)),
                pa.array(rec["ts_sec"] + rec["ts_usec"] / 1e6),
                pa.array(rec["src"].astype(np.int64)),
                pa.array(rec["dst"].astype(np.int64)),
                pa.array(rec["sport"]),
                pa.array(rec["dport"]),
                pa.array(rec["proto_len"] & 0xFF),
                pa.array(rec["proto_len"] >> 8),
                pa.array(lengths[a:b]),
                pa.array(labels[a:b].astype(np.int32)),
                cats.take(pa.array(codes[a:b])),
                tokens,
            ], schema=schema)
            w.write_batch(batch)
    return n


def export(cfg: dict) -> None:
    from packet2vec.config import spark_path

    working = Path(cfg["working"])
    p2v = pp.Packet2Vec(None, cfg["labels"], cfg["options"]["debug"])
    names: list[str] = []
    for split, split_dir in (("train", working), ("test", working / "test")):
        stems = _stems(split_dir)
        if not stems:
            continue
        out_dir = ensure_dir(spark_path(cfg, "packets", f"split={split}"))
        for old in out_dir.glob("*.parquet"):
            old.unlink()
        for stem in stems:
            info = str(split_dir / "pcaps" / f"{stem}.bin")
            labels = p2v.generateY(info)
            codes = p2v.attackCodes(info, names)
            n = _write_pcap(split_dir, stem, labels, codes, names, out_dir / f"{stem}.parquet")
            print(f"[packets] {split}/{stem}: {n} packets, {int(labels.sum())} malicious", flush=True)
