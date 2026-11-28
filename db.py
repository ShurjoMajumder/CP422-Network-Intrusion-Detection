"""Triage database layer. SQLite (local dev) or JDBC (e.g. PostgreSQL on a cluster).

Tables
  anomalies : flows whose K-Means distance exceeds the threshold
  alerts    : streaming port-scan alerts (one row per (window_start, srcip))
"""
import sqlite3
from typing import Iterable

from pyspark.sql import DataFrame

import config

SQLITE_DDL = [
    """CREATE TABLE IF NOT EXISTS anomalies (
        srcip TEXT, sport INTEGER, dstip TEXT, dsport INTEGER, proto TEXT, state TEXT, service TEXT,
        dur REAL, sbytes REAL, dbytes REAL, spkts REAL, dpkts REAL, stime TEXT,
        cluster INTEGER, anomaly_score REAL, attack_cat TEXT, label INTEGER)""",
    "CREATE INDEX IF NOT EXISTS ix_anom_score ON anomalies(anomaly_score DESC)",
    "CREATE INDEX IF NOT EXISTS ix_anom_src ON anomalies(srcip)",
    "CREATE INDEX IF NOT EXISTS ix_anom_time ON anomalies(stime)",
    """CREATE TABLE IF NOT EXISTS alerts (
        window_start TEXT, window_end TEXT, srcip TEXT, conn_count INTEGER,
        distinct_dports INTEGER, distinct_dstips INTEGER, severity TEXT, created_at TEXT,
        PRIMARY KEY (window_start, srcip))""",
    "CREATE INDEX IF NOT EXISTS ix_alert_src ON alerts(srcip)",
]


def _sqlite_path(url: str) -> str:
    return url.replace("sqlite:///", "", 1)


def init_db(url: str = config.DB_URL) -> None:
    if url.startswith("sqlite:"):
        with sqlite3.connect(_sqlite_path(url)) as con:
            for stmt in SQLITE_DDL:
                con.execute(stmt)
    # JDBC targets: create the tables once with the equivalent DDL (see README).


def _chunks(it: Iterable, n: int):
    buf = []
    for row in it:
        buf.append(tuple(row))
        if len(buf) >= n:
            yield buf
            buf = []
    if buf:
        yield buf


def write_df(df: DataFrame, table: str, url: str = config.DB_URL, mode: str = "append", chunk: int = 20000) -> None:
    """Persist a DataFrame. Column names must match the table. Timestamps must already be strings (SQLite)."""
    if url.startswith("jdbc:"):
        w = df.write.format("jdbc").option("url", url).option("dbtable", table).option("driver", config.DB_DRIVER)
        if config.DB_USER:
            w = w.option("user", config.DB_USER).option("password", config.DB_PASSWORD)
        if mode == "overwrite":
            w = w.option("truncate", "true")
        w.mode(mode).save()
        return

    init_db(url)
    cols = df.columns
    sql = f"INSERT OR REPLACE INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})"
    with sqlite3.connect(_sqlite_path(url)) as con:
        if mode == "overwrite":
            con.execute(f"DELETE FROM {table}")
        for rows in _chunks(df.toLocalIterator(), chunk):  # streams partitions to the driver
            con.executemany(sql, rows)
