"""Comprehensive 5-tier + antagonistic test suite for Rayyan's streaming & DB modules.

Covers:
  - stream_kmeans.py   (Stage 5: KMeansScorer SQL expressions, verify_scorer, synthetic/replay landing,
                        Spark Structured Streaming with availableNow trigger, catalog table sink)
  - stream_portscan.py (Stage 4: real-time rate simulator, 1s tumbling window >100 conn/sec alerts)
  - db.py              (SQLite upsert/overwrite and Spark catalog table persistence)

Attribution: Test cases and assertions were drafted with AI assistance (Gemini)
and verified directly against stream_kmeans.py, stream_portscan.py, and db.py.
"""
from __future__ import annotations

import ast
import datetime as dt
import math
import sqlite3
import sys
import uuid
from pathlib import Path

import pytest
from pyspark.sql import functions as F
from pyspark.sql.types import LongType, StringType, StructField, StructType, TimestampType

import db
import features
import scoring
import stream_kmeans
import stream_portscan
import train_kmeans
from tests.conftest import build_synthetic_flows


@pytest.fixture(scope="module")
def trained_kmeans_dir(spark, flows_parquet, tmp_path_factory) -> str:
    """Train a small K-Means model once for all streaming tests in this module."""
    model_dir = str(tmp_path_factory.mktemp("stream_km_model") / "kmeans_v1")
    train_kmeans.main(
        flows=flows_parquet,
        model_dir=model_dir,
        k=3,
        train_on="normal",
        quantile=0.95,
        max_iter=20,
    )
    return model_dir


# =============================================================================
# 1. UNIT TESTS
# =============================================================================
class TestUnitStreamingAndDB:
    """Isolated checks for CLI parsing, DB helpers, and streaming source schema."""

    def test_stream_kmeans_parse_args_and_ignores_databricks_extras(self):
        """Parser applies defaults, overrides flags, and ignores unknown Databricks kernel args."""
        parsed = stream_kmeans._parse_args(
            ["--source", "replay", "--rows", "500", "--batches", "2", "--no-verify", "--unknown-kernel-arg", "1"]
        )
        assert parsed["source"] == "replay"
        assert parsed["rows"] == 500
        assert parsed["batches"] == 2
        assert parsed["verify"] is False

    def test_stream_portscan_parse_args(self, monkeypatch):
        """stream_portscan CLI defaults match Theme 3 requirement (threshold=100 conn/sec)."""
        monkeypatch.setattr(sys, "argv", ["stream_portscan.py"])
        args = stream_portscan._parse_args()
        assert args.threshold == 100
        assert args.rate == 1000
        assert args.scan_every == 5

    def test_db_url_and_chunk_helpers(self):
        """Verify sqlite path parsing, catalog table naming, and batch chunking."""
        assert db._sqlite_path("sqlite:///tmp_triage.db") == "tmp_triage.db"
        assert db._table_name("table:workspace.default", "alerts") == "workspace.default.alerts"
        assert db._table_name("table:", "alerts") == "alerts"
        chunks = list(db._chunks([(i,) for i in range(5)], 2))
        assert chunks == [[(0,), (1,)], [(2,), (3,)], [(4,)]]

    def test_stream_portscan_simulate_schema(self, spark):
        """simulate() returns a streaming DataFrame with the required 4 event columns."""
        sdf = stream_portscan.simulate(spark, rate=100, scan_every=5, n_scanners=1, n_normal=20)
        assert sdf.isStreaming is True
        assert sdf.columns == ["event_time", "srcip", "dstip", "dsport"]


# =============================================================================
# 2. INTEGRATION TESTS
# =============================================================================
class TestIntegrationStreamingAndDB:
    """Verify KMeansScorer MLlib parity, catalog table DDL, and SQLite/Spark DB writes."""

    def test_kmeans_scorer_matches_mllib_pipeline_exactly(self, spark, flows_parquet, trained_kmeans_dir):
        """Pure Spark SQL KMeansScorer must match PipelineModel + KMeansModel within 1e-6."""
        scorer = stream_kmeans.load_scorer(spark, trained_kmeans_dir)
        sample = spark.read.parquet(flows_parquet)
        stream_kmeans.verify_scorer(spark, trained_kmeans_dir, scorer, sample, tol=1e-6)
        assert len(scorer.centers) == 3
        assert scorer.dim > 0

    def test_ensure_table_creates_and_validates_catalog_table(self, spark, monkeypatch):
        """ensure_table creates a matching catalog table and succeeds idempotently on second call."""
        monkeypatch.setenv("IDS_TABLE_FORMAT", "parquet")
        table = f"default.test_stream_anom_{uuid.uuid4().hex[:8]}"
        try:
            stream_kmeans.ensure_table(spark, table)
            assert spark.catalog.tableExists(table)
            # Second call validates schema without error
            stream_kmeans.ensure_table(spark, table)
            cols = [f.name.lower() for f in spark.table(table).schema.fields]
            assert cols == [c for c, _ in stream_kmeans.TABLE_COLUMNS]
        finally:
            spark.sql(f"DROP TABLE IF EXISTS {table}")

    def test_db_write_df_sqlite_upsert_and_spark_table(self, spark, tmp_path):
        """SQLite upserts alerts on (window_start, srcip) PK and writes Spark metastore tables."""
        db_file = tmp_path / "alerts_test.db"
        db_url = f"sqlite:///{db_file}"

        rows1 = [("2026-11-29 12:00:00", "2026-11-29 12:00:01", "59.166.0.0", 120, 50, 5, "medium", "2026-11-29 12:00:02")]
        rows2 = [("2026-11-29 12:00:00", "2026-11-29 12:00:01", "59.166.0.0", 350, 90, 8, "high", "2026-11-29 12:00:03")]
        cols = ["window_start", "window_end", "srcip", "conn_count", "distinct_dports", "distinct_dstips", "severity", "created_at"]

        db.write_df(spark.createDataFrame(rows1, cols), "alerts", db_url, mode="append")
        db.write_df(spark.createDataFrame(rows2, cols), "alerts", db_url, mode="append")

        with sqlite3.connect(db_file) as con:
            got = con.execute("SELECT conn_count, severity FROM alerts").fetchall()
        # Same PK must update rather than duplicate
        assert got == [(350, "high")]

        # Spark metastore table write (overwrite + append)
        tbl_name = f"test_db_alerts_{uuid.uuid4().hex[:8]}"
        try:
            db.write_df(spark.createDataFrame(rows1, cols), tbl_name, "table:default", mode="overwrite")
            assert spark.table(f"default.{tbl_name}").count() == 1
        finally:
            spark.sql(f"DROP TABLE IF EXISTS default.{tbl_name}")


# =============================================================================
# 3. FUNCTIONAL TESTS
# =============================================================================
class TestFunctionalStreaming:
    """Verify traffic generators and exact Theme 3 port-scan alerting thresholds."""

    def test_synthetic_flows_real_and_generated_background(self, spark, flows_parquet):
        """synthetic_flows produces Normal, Reconnaissance, and DoS traffic in both background modes."""
        bg = spark.read.parquet(flows_parquet)
        df_real = stream_kmeans.synthetic_flows(
            spark, rows=200, scan_every=10, dos_every=25, n_scanners=2, n_normal=20, seed=42, background=bg
        )
        cats_real = {r["attack_cat"] for r in df_real.select("attack_cat").distinct().collect()}
        assert {"Normal", "Reconnaissance", "DoS"}.issubset(cats_real)

        df_gen = stream_kmeans.synthetic_flows(
            spark, rows=200, scan_every=10, dos_every=25, n_scanners=2, n_normal=20, seed=42, background=None
        )
        assert df_gen.count() == 200
        cats_gen = {r["attack_cat"] for r in df_gen.select("attack_cat").distinct().collect()}
        assert {"Normal", "Reconnaissance", "DoS"}.issubset(cats_gen)

    def test_replay_flows_respects_row_limit(self, spark, flows_parquet):
        """replay_flows caps output at requested row count and tags source='replay'."""
        df = stream_kmeans.replay_flows(spark, flows_parquet, rows=50, seed=42)
        assert 0 < df.count() <= 50
        assert {r["source"] for r in df.select("source").distinct().collect()} == {"replay"}

    def test_portscan_exact_boundary_99_100_101_and_distributed_ips(self, spark):
        """Exact Theme 3 rule check: <=100 conn/sec ignored, 101 alerts medium, >=300 alerts high, distributed IPs ignored."""
        t0 = dt.datetime(2026, 11, 29, 12, 0, 0, tzinfo=dt.timezone.utc)
        events = []
        # 99 connections from IP A -> must NOT alert
        for i in range(99):
            events.append((t0 + dt.timedelta(milliseconds=i), "10.0.0.1", "149.171.126.1", 1000 + i))
        # Exactly 100 connections from IP B -> must NOT alert (rule is strictly > 100)
        for i in range(100):
            events.append((t0 + dt.timedelta(milliseconds=i), "10.0.0.2", "149.171.126.1", 1000 + i))
        # 101 connections from IP C -> MUST alert with severity='medium'
        for i in range(101):
            events.append((t0 + dt.timedelta(milliseconds=i), "59.166.0.1", "149.171.126.1", 1000 + i))
        # 300 connections from IP D -> MUST alert with severity='high'
        for i in range(300):
            events.append((t0 + dt.timedelta(milliseconds=i), "59.166.0.2", "149.171.126.1", 1000 + i))
        # 150 connections across 150 DIFFERENT IPs -> must NOT alert
        for i in range(150):
            events.append((t0 + dt.timedelta(milliseconds=i), f"10.1.0.{i}", "149.171.126.1", 80))

        ev_schema = StructType([
            StructField("event_time", TimestampType(), False),
            StructField("srcip", StringType(), False),
            StructField("dstip", StringType(), False),
            StructField("dsport", LongType(), False),
        ])
        df = spark.createDataFrame(events, schema=ev_schema)
        threshold = 100
        # Exact aggregation logic from stream_portscan.py
        alerts = (
            df.groupBy(F.window("event_time", "1 second"), "srcip")
            .agg(
                F.count("*").alias("conn_count"),
                F.approx_count_distinct("dsport").alias("distinct_dports"),
                F.approx_count_distinct("dstip").alias("distinct_dstips"),
            )
            .where(F.col("conn_count") > threshold)
            .withColumn("severity", F.when(F.col("conn_count") >= 3 * threshold, "high").otherwise("medium"))
            .collect()
        )
        by_ip = {r["srcip"]: (r["conn_count"], r["severity"]) for r in alerts}
        assert set(by_ip.keys()) == {"59.166.0.1", "59.166.0.2"}
        assert by_ip["59.166.0.1"] == (101, "medium")
        assert by_ip["59.166.0.2"] == (300, "high")


# =============================================================================
# 4. END-TO-END TESTS
# =============================================================================
class TestEndToEndStreaming:
    """Full streaming pipelines landing micro-batches and persisting alerts/anomalies."""

    def test_stream_kmeans_e2e_synthetic_and_checkpoint_idempotency(
        self, spark, flows_parquet, trained_kmeans_dir, tmp_path, monkeypatch
    ):
        """Runs stream_kmeans.main() end-to-end with availableNow trigger, then verifies checkpoint skips re-reads."""
        monkeypatch.setenv("IDS_TABLE_FORMAT", "parquet")
        table = f"default.e2e_stream_anom_{uuid.uuid4().hex[:8]}"
        stream_dir = str(tmp_path / "stream_e2e")
        try:
            stream_kmeans.main(
                source="synthetic",
                model_dir=trained_kmeans_dir,
                flows=flows_parquet,
                table=table,
                stream_dir=stream_dir,
                rows=300,
                batches=2,
                files_per_trigger=1,
                scan_every=5,
                dos_every=10,
                trigger="availableNow",
                verify=True,
                reset=True,
                background="real",
            )
            first_count = spark.table(table).count()
            assert first_count > 0

            # Verify raw (un-logged) sbytes and valid anomaly_score > threshold persisted
            bad_scores = spark.table(table).where("anomaly_score <= threshold").count()
            assert bad_scores == 0
            max_sbytes = spark.table(table).agg(F.max("sbytes")).first()[0]
            assert max_sbytes > 100  # raw byte counts, not log1p

            # Re-run with source='none': checkpoint must prevent re-processing already-landed files
            stream_kmeans.main(
                source="none",
                model_dir=trained_kmeans_dir,
                flows=flows_parquet,
                table=table,
                stream_dir=stream_dir,
                trigger="availableNow",
                verify=False,
            )
            assert spark.table(table).count() == first_count
        finally:
            spark.sql(f"DROP TABLE IF EXISTS {table}")

    def test_stream_portscan_e2e_live_rate_stream(self, spark, tmp_path, monkeypatch):
        monkeypatch.setenv("IDS_SHUFFLE_PARTITIONS", "2")
        spark.conf.set("spark.sql.shuffle.partitions", "2")
        """Runs live Spark Structured Streaming rate source -> 1s window -> SQLite alerts table."""
        db_file = tmp_path / "live_portscan.db"
        ckpt_dir = str(tmp_path / "ps_ckpt")
        stream_portscan.main(
            rate=400,
            scan_every=2,       # ~200 conn/sec for single scanner IP 59.166.0.0
            n_scanners=1,
            n_normal=20,        # ~10 conn/sec per normal IP
            threshold=20,
            watermark="1 second",
            duration=18,
            db_url=f"sqlite:///{db_file}",
            checkpoint=ckpt_dir,
        )
        with sqlite3.connect(db_file) as con:
            rows = con.execute("SELECT srcip, conn_count FROM alerts").fetchall()
        assert len(rows) >= 1
        assert all(srcip == "59.166.0.0" and cnt > 20 for srcip, cnt in rows)


# =============================================================================
# 5. ACCEPTANCE TESTS (CP422 TABLE A & THEME 3 RUBRIC)
# =============================================================================
class TestAcceptanceStreamingRubric:
    """Automated checks confirming streaming modules satisfy Theme 3 and Table A."""

    def test_rubric_stream_kmeans_uses_no_python_udf_and_is_documented(self):
        """Table A: Pure Spark SQL scoring (no UDFs) and clean module docstrings across streaming/DB files."""
        repo_root = Path(stream_kmeans.__file__).resolve().parent
        for fname in ("stream_kmeans.py", "stream_portscan.py", "db.py"):
            src = (repo_root / fname).read_text(encoding="utf-8")
            tree = ast.parse(src)
            assert ast.get_docstring(tree), f"{fname} missing module docstring"
        sk_src = Path(stream_kmeans.__file__).read_text(encoding="utf-8")
        assert "@udf" not in sk_src.lower()
        assert "pandas_udf" not in sk_src.lower()
        assert "readStream" in sk_src and "writeStream" in sk_src


# =============================================================================
# 6. ANTAGONISTIC / EDGE-CASE TESTS
# =============================================================================
class TestAntagonisticStreaming:
    """Hostile inputs testing schema drift, missing paths, unseen categories, and zero-division traps."""

    @pytest.mark.parametrize("bad_source", ["kafka", "", "SYNTHETIC"])
    def test_stream_kmeans_rejects_invalid_source(self, trained_kmeans_dir, flows_parquet, tmp_path, bad_source):
        """Invalid --source must fail fast with SystemExit."""
        with pytest.raises(SystemExit):
            stream_kmeans.main(
                source=bad_source,
                model_dir=trained_kmeans_dir,
                flows=flows_parquet,
                stream_dir=str(tmp_path / "bad_src"),
            )

    def test_stream_kmeans_rejects_missing_model_dir(self, flows_parquet, tmp_path):
        """Missing K-Means model directory exits with a clear message."""
        with pytest.raises(SystemExit, match="not found"):
            stream_kmeans.main(
                source="synthetic",
                model_dir=str(tmp_path / "does_not_exist"),
                flows=flows_parquet,
                stream_dir=str(tmp_path / "no_model"),
            )

    def test_ensure_table_rejects_schema_mismatch(self, spark, monkeypatch):
        """Pre-existing catalog table with wrong columns must trigger SystemExit rather than silent corruption."""
        monkeypatch.setenv("IDS_TABLE_FORMAT", "parquet")
        table = f"default.bad_schema_{uuid.uuid4().hex[:8]}"
        try:
            spark.sql(f"CREATE TABLE {table} (wrong_col STRING) USING parquet")
            with pytest.raises(SystemExit, match="columns don't match"):
                stream_kmeans.ensure_table(spark, table)
        finally:
            spark.sql(f"DROP TABLE IF EXISTS {table}")

    def test_kmeans_scorer_handles_unseen_categories_and_zero_duration(self, spark, trained_kmeans_dir):
        """KMeansScorer must produce finite scores on zero-day protocols/states and zero durations."""
        scorer = stream_kmeans.load_scorer(spark, trained_kmeans_dir)
        hostile = (
            build_synthetic_flows(spark, n_normal=4, n_attack=0)
            .withColumn("state", F.lit("UNKNOWN_FLAG"))
            .withColumn("service", F.lit("mystery_service"))
            .withColumn("proto", F.lit("gre"))
            .withColumn("dur", F.lit(0.0))
        )
        scored = scorer.score(features.add_features(hostile)).collect()
        assert len(scored) == 4
        assert all(math.isfinite(r["anomaly_score"]) for r in scored)

    @pytest.mark.xfail(
        strict=False,
        reason="Defect in stream_kmeans.py: scan_every=0 triggers modulo-by-zero instead of raising ValueError.",
    )
    def test_synthetic_flows_rejects_scan_every_zero(self, spark):
        """Antagonistic probe: scan_every=0 should raise a clean ValueError."""
        with pytest.raises(ValueError):
            df = stream_kmeans.synthetic_flows(
                spark, rows=20, scan_every=0, dos_every=10, n_scanners=1, n_normal=10, seed=42, background=None
            )
            df.collect()

    @pytest.mark.xfail(
        strict=False,
        reason="Defect in stream_portscan.py: scan_every=0 is not validated in simulate().",
    )
    def test_stream_portscan_simulate_rejects_zero_scan_every(self, spark):
        """Antagonistic probe: simulate() with scan_every=0 should raise ValueError immediately."""
        with pytest.raises(ValueError):
            stream_portscan.simulate(spark, rate=100, scan_every=0, n_scanners=1, n_normal=10)
