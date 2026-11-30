"""Shared pytest fixtures for the CP422 K-Means intrusion detection pipeline.

Provides a session-scoped SparkSession configured for fast deterministic testing
and synthetic UNSW-NB15 flow generators (both clean Parquet and dirty raw CSV).

Attribution: Test scaffolding and antagonistic test cases were developed with
AI assistance (Gemini) and reviewed/verified against the CP422 project rubric.
"""
from __future__ import annotations

import datetime as dt
import random
from pathlib import Path

import pytest
from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.types import (
    DoubleType,
    LongType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

import schema


@pytest.fixture(scope="session")
def spark() -> SparkSession:
    """Single local SparkSession reused by config.get_spark() across all tests."""
    session = (
        SparkSession.builder.master("local[2]")
        .appName("cp422-kmeans-tests")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


def _flow_schema() -> StructType:
    """Typed schema matching the Parquet output of ingest.clean()."""
    fields = []
    for c in schema.COLUMNS:
        if c in schema.STR_COLS:
            fields.append(StructField(c, StringType(), True))
        elif c in schema.DOUBLE_COLS:
            fields.append(StructField(c, DoubleType(), True))
        elif c in ("stime", "ltime"):
            fields.append(StructField(c, TimestampType(), True))
        else:
            fields.append(StructField(c, LongType(), True))
    return StructType(fields)


def build_synthetic_flows(
    spark: SparkSession,
    n_normal: int = 450,
    n_attack: int = 60,
    seed: int = 42,
) -> DataFrame:
    """Create a synthetic UNSW-NB15 DataFrame with 3 tight normal clusters and distinct attacks.

    Using >=450 normal rows ensures train_kmeans.py's 10% Silhouette sample
    (train_f.sample(False, 0.1, SEED)) retains ~45 points across distinct clusters.
    """
    rng = random.Random(seed)
    t0 = dt.datetime(2015, 1, 22, 12, 0, 0, tzinfo=dt.timezone.utc)
    rows = []

    # Three distinct normal traffic profiles: HTTP, DNS, SSH
    profiles = [
        ("tcp", "FIN", "http", 80, 0.5, 1200, 4500, 10, 12, 62, 29, 2e4, 6e4),
        ("udp", "CON", "dns", 53, 0.05, 150, 300, 2, 2, 31, 29, 2e4, 4e4),
        ("tcp", "FIN", "ssh", 22, 2.0, 3000, 3200, 25, 24, 62, 60, 1e4, 1e4),
    ]

    for i in range(n_normal):
        proto, state, svc, dport, dur, sb, db_, sp, dp, sttl, dttl, sl, dl = profiles[i % 3]
        jitter = lambda base: max(0.001, base * (1.0 + rng.uniform(-0.15, 0.15)))
        ts = t0 + dt.timedelta(seconds=i)
        row = {c: 0 for c in schema.COLUMNS}
        row.update(
            srcip=f"59.166.0.{i % 10}",
            sport=10000 + (i % 50000),
            dstip=f"149.171.126.{i % 10}",
            dsport=dport,
            proto=proto,
            state=state,
            service=svc,
            dur=float(jitter(dur)),
            sbytes=int(jitter(sb)),
            dbytes=int(jitter(db_)),
            sttl=sttl,
            dttl=dttl,
            sloss=0,
            dloss=0,
            sload=float(jitter(sl)),
            dload=float(jitter(dl)),
            spkts=int(max(1, jitter(sp))),
            dpkts=int(max(1, jitter(dp))),
            smeansz=int(sb // max(sp, 1)),
            dmeansz=int(db_ // max(dp, 1)),
            sjit=float(rng.uniform(1.0, 5.0)),
            djit=float(rng.uniform(1.0, 5.0)),
            stime=ts,
            ltime=ts + dt.timedelta(seconds=1),
            sintpkt=float(rng.uniform(5.0, 15.0)),
            dintpkt=float(rng.uniform(5.0, 15.0)),
            tcprtt=float(rng.uniform(0.001, 0.01)),
            synack=0.002,
            ackdat=0.002,
            attack_cat="Normal",
            label=0,
        )
        rows.append(tuple(row[c] for c in schema.COLUMNS))

    # Extreme anomalous flows (DoS / Exploits) far from normal centroids
    attack_cats = ["DoS", "Exploits", "Reconnaissance"]
    for i in range(n_attack):
        ts = t0 + dt.timedelta(seconds=n_normal + i)
        row = {c: 0 for c in schema.COLUMNS}
        row.update(
            srcip=f"175.45.176.{i % 4}",
            sport=40000 + i,
            dstip=f"149.171.126.{i % 5}",
            dsport=445,
            proto="icmp",
            state="INT",
            service="-",
            dur=0.001,
            sbytes=int(500_000 * rng.uniform(0.8, 1.5)),
            dbytes=0,
            sttl=254,
            dttl=0,
            sloss=50,
            dloss=50,
            sload=float(1e9 * rng.uniform(0.8, 1.5)),
            dload=0.0,
            spkts=5000,
            dpkts=0,
            smeansz=1500,
            dmeansz=0,
            sjit=5000.0,
            djit=5000.0,
            stime=ts,
            ltime=ts + dt.timedelta(seconds=1),
            sintpkt=1000.0,
            dintpkt=1000.0,
            tcprtt=5.0,
            synack=2.5,
            ackdat=2.5,
            attack_cat=attack_cats[i % len(attack_cats)],
            label=1,
        )
        rows.append(tuple(row[c] for c in schema.COLUMNS))

    return spark.createDataFrame(rows, schema=_flow_schema())


@pytest.fixture(scope="session")
def flows_parquet(spark: SparkSession, tmp_path_factory) -> str:
    """Reusable synthetic Parquet dataset on disk for K-Means tests."""
    out = tmp_path_factory.mktemp("flows_data") / "flows"
    build_synthetic_flows(spark).write.mode("overwrite").parquet(str(out))
    return str(out)


def write_raw_unsw_csv(path: Path, n_normal: int = 360, n_attack: int = 45, seed: int = 7) -> Path:
    """Write a headerless 49-column raw UNSW-NB15 CSV containing real-world quirks.

    Injects hex ports ('0xc0a8'), '-' ports, blank attack_cat for normal rows,
    'Backdoor' singular typo, and leading/trailing spaces for E2E ingest testing.
    """
    rng = random.Random(seed)
    t0 = 1421927414
    lines = []

    profiles = [
        ("tcp", "FIN", "http", "80", 0.5, 1200, 4500, 10, 12, 62, 29, 2e4, 6e4),
        ("udp", "CON", "dns", "53", 0.05, 150, 300, 2, 2, 31, 29, 2e4, 4e4),
        ("tcp", "FIN", "ssh", "22", 2.0, 3000, 3200, 25, 24, 62, 60, 1e4, 1e4),
    ]

    for i in range(n_normal):
        proto, state, svc, dport, dur, sb, db_, sp, dp, sttl, dttl, sl, dl = profiles[i % 3]
        vals = {c: "0" for c in schema.COLUMNS}
        vals.update(
            srcip=f" 59.166.0.{i % 10} ",
            sport="-" if i % 50 == 0 else str(10000 + i),
            dstip=f"149.171.126.{i % 5}",
            dsport="0xc0a8" if i % 60 == 0 else dport,
            proto=proto,
            state=state,
            service=svc,
            dur=f"{dur * rng.uniform(0.85, 1.15):.4f}",
            sbytes=str(int(sb * rng.uniform(0.85, 1.15))),
            dbytes=str(int(db_ * rng.uniform(0.85, 1.15))),
            sttl=str(sttl),
            dttl=str(dttl),
            sload=f"{sl:.2f}",
            dload=f"{dl:.2f}",
            spkts=str(sp),
            dpkts=str(dp),
            smeansz=str(sb // sp),
            dmeansz=str(db_ // dp),
            stime=str(t0 + i),
            ltime=str(t0 + i + 1),
            ct_ftp_cmd=" ",
            attack_cat="",
            label="0",
        )
        lines.append(",".join(vals[c] for c in schema.COLUMNS))

    for i in range(n_attack):
        vals = {c: "0" for c in schema.COLUMNS}
        vals.update(
            srcip=f"175.45.176.{i % 4}",
            sport=str(40000 + i),
            dstip="149.171.126.9",
            dsport="445",
            proto="icmp",
            state="INT",
            service="-",
            dur="0.001",
            sbytes=str(int(600_000 * rng.uniform(0.9, 1.4))),
            dbytes="0",
            sttl="254",
            dttl="0",
            sloss="50",
            dloss="50",
            sload="1000000000.0",
            dload="0.0",
            spkts="5000",
            dpkts="0",
            smeansz="1500",
            dmeansz="0",
            sjit="5000.0",
            djit="5000.0",
            stime=str(t0 + n_normal + i),
            ltime=str(t0 + n_normal + i + 1),
            sintpkt="1000.0",
            dintpkt="1000.0",
            tcprtt="5.0",
            attack_cat="Backdoor" if i % 2 == 0 else "Exploits",
            label="1",
        )
        lines.append(",".join(vals[c] for c in schema.COLUMNS))

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
