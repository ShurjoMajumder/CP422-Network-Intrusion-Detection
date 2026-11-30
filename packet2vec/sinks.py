"""Alert outputs for streaming mode: console, JSON Lines, SQLite (table packet_alerts)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

ALERT_FIELDS = ["window_start", "window_end", "srcip", "sport", "dstip", "dport", "proto", "n_packets", "max_score",
                "mean_score", "first_seen", "last_seen", "model_name", "n_labelled_malicious"]

SQLITE_DDL = [
    """CREATE TABLE IF NOT EXISTS packet_alerts (
        window_start TEXT, window_end TEXT, srcip TEXT, sport INTEGER, dstip TEXT, dport INTEGER, proto TEXT,
        n_packets INTEGER, max_score REAL, mean_score REAL, first_seen TEXT, last_seen TEXT, model_name TEXT,
        n_labelled_malicious INTEGER,
        PRIMARY KEY (window_start, srcip, sport, dstip, dport, proto, model_name))""",
    "CREATE INDEX IF NOT EXISTS ix_palert_src ON packet_alerts(srcip)",
    "CREATE INDEX IF NOT EXISTS ix_palert_score ON packet_alerts(max_score DESC)",
]


class ConsoleSink:
    def write(self, alerts: list[dict]) -> None:
        for a in alerts:
            print(f"[ALERT] {a['window_start']} {a['proto']} {a['srcip']}:{a['sport']} -> {a['dstip']}:{a['dport']} "
                  f"packets={a['n_packets']} max={a['max_score']:.3f}", flush=True)

    def close(self) -> None:
        pass


class JsonlSink:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")

    def write(self, alerts: list[dict]) -> None:
        for a in alerts:
            self.f.write(json.dumps(a) + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()


class SqliteSink:
    """Upserts into packet_alerts in the same SQLite file as the flow pipeline's triage tables."""

    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(path)
        self._upgrade_key()
        for stmt in SQLITE_DDL:
            self.con.execute(stmt)
        self.sql = (f"INSERT OR REPLACE INTO packet_alerts ({','.join(ALERT_FIELDS)}) "
                    f"VALUES ({','.join('?' * len(ALERT_FIELDS))})")

    def _upgrade_key(self) -> None:
        """Older tables keyed alerts without model_name, so several classifiers flagging the same flow overwrote
        each other. Rebuild such a table with the new key, keeping its rows."""
        cols = self.con.execute("PRAGMA table_info(packet_alerts)").fetchall()
        if not cols or any(c[1] == "model_name" and c[5] > 0 for c in cols):
            return
        self.con.execute("ALTER TABLE packet_alerts RENAME TO packet_alerts_old")
        self.con.execute("DROP INDEX IF EXISTS ix_palert_src")
        self.con.execute("DROP INDEX IF EXISTS ix_palert_score")
        self.con.execute(SQLITE_DDL[0])
        self.con.execute(f"INSERT OR REPLACE INTO packet_alerts ({','.join(ALERT_FIELDS)}) "
                         f"SELECT {','.join(ALERT_FIELDS)} FROM packet_alerts_old")
        self.con.execute("DROP TABLE packet_alerts_old")
        self.con.commit()

    def write(self, alerts: list[dict]) -> None:
        if alerts:
            self.con.executemany(self.sql, [tuple(a[k] for k in ALERT_FIELDS) for a in alerts])
            self.con.commit()

    def close(self) -> None:
        self.con.close()


def make_sinks(names, stream_cfg: dict) -> list:
    out = []
    for n in names:
        n = n.strip().lower()
        if n == "console":
            out.append(ConsoleSink())
        elif n == "jsonl":
            out.append(JsonlSink(stream_cfg["jsonl_path"]))
        elif n == "sqlite":
            out.append(SqliteSink(stream_cfg["sqlite_path"]))
        elif n:
            raise ValueError(f"unknown sink {n!r} (use console, jsonl, sqlite)")
    return out
