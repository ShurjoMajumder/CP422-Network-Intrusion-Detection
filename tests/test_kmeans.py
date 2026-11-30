"""Comprehensive 5-tier + antagonistic test suite for the CP422 K-Means pipeline.

Tiers covered:
  1. Unit tests        : CLI parsing, feature engineering, MLlib pipeline stages, Euclidean scoring, JSON I/O
  2. Integration tests : features -> MLlib Pipeline -> KMeans -> scoring -> Parquet/SQLite persistence
  3. Functional tests  : normal vs. attack separation, select_k tuning, train_on='all', quantile monotonicity
  4. End-to-End tests  : raw dirty UNSW-NB15 CSV -> ingest -> train_kmeans -> score_batch -> triage DB
  5. Acceptance tests  : strict automated checks against CP422 Table A rubric criteria
  6. Antagonistic tests: edge cases, malformed inputs, unseen categories, extreme spikes, and defect probes

Attribution: Test cases and assertions were drafted with AI assistance (Gemini)
and verified directly against train_kmeans.py, features.py, scoring.py, and score_batch.py.
"""
from __future__ import annotations

import ast
import math
import sqlite3
import sys
from pathlib import Path

import pytest
from pyspark.ml import PipelineModel
from pyspark.ml.clustering import KMeans, KMeansModel
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.linalg import Vectors
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, LongType, StringType, StructField, StructType

import config
import features
import ingest
import score_batch
import scoring
import train_kmeans
from tests.conftest import build_synthetic_flows, write_raw_unsw_csv


# =============================================================================
# 1. UNIT TESTS
# =============================================================================
class TestUnitKMeans:
    """Isolated unit checks for train_kmeans, features, scoring, and score_batch helpers."""

    def test_parse_args_defaults(self, monkeypatch):
        """CLI parser populates expected default arguments when no flags are passed."""
        monkeypatch.setattr(sys, "argv", ["train_kmeans.py"])
        args = train_kmeans._parse_args()
        assert args.k == 8
        assert args.select_k == ""
        assert args.train_on == "normal"
        assert args.quantile == pytest.approx(0.99)
        assert args.max_iter == 50

    def test_parse_args_custom_flags(self, monkeypatch):
        """CLI parser correctly overrides all training options."""
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "train_kmeans.py",
                "--flows", "/tmp/f",
                "--model-dir", "/tmp/m",
                "--k", "4",
                "--select-k", "2,4,6",
                "--train-on", "all",
                "--quantile", "0.95",
                "--max-iter", "25",
            ],
        )
        args = train_kmeans._parse_args()
        assert args.flows == "/tmp/f"
        assert args.model_dir == "/tmp/m"
        assert args.k == 4
        assert args.select_k == "2,4,6"
        assert args.train_on == "all"
        assert args.quantile == pytest.approx(0.95)
        assert args.max_iter == 25

    def test_score_batch_parse_args(self, monkeypatch):
        """score_batch CLI parser binds --flows, --model-dir, and --db."""
        monkeypatch.setattr(
            sys,
            "argv",
            ["score_batch.py", "--flows", "/tmp/f", "--model-dir", "/tmp/m", "--db", "sqlite:///t.db"],
        )
        args = score_batch._parse_args()
        assert args.flows == "/tmp/f"
        assert args.model_dir == "/tmp/m"
        assert args.db_url == "sqlite:///t.db"

    def test_add_features_transformations(self, spark):
        """Verify proto_grp bucketing, pkt_rate formula, and log1p scaling."""
        df = build_synthetic_flows(spark, n_normal=6, n_attack=2)
        out = features.add_features(df)
        assert "proto_grp" in out.columns
        assert "pkt_rate" in out.columns

        proto_groups = {r["proto_grp"] for r in out.select("proto_grp").distinct().collect()}
        assert proto_groups.issubset({"tcp", "udp", "other"})
        assert "other" in proto_groups  # icmp attack maps to 'other'

        # Verify log1p(sbytes) on a known row
        sample_raw = df.where(F.col("label") == 1).first()
        sample_feat = features.add_features(df.where(F.col("stime") == sample_raw["stime"])).first()
        expected_sbytes = math.log1p(max(float(sample_raw["sbytes"]), 0.0))
        expected_pkt_rate = math.log1p(
            (sample_raw["spkts"] + sample_raw["dpkts"]) / max(sample_raw["dur"], 1e-3)
        )
        assert sample_feat["sbytes"] == pytest.approx(expected_sbytes, rel=1e-5)
        assert sample_feat["pkt_rate"] == pytest.approx(expected_pkt_rate, rel=1e-5)

    def test_build_pipeline_stages_and_handle_invalid(self):
        """Pipeline must contain StringIndexer -> OneHotEncoder -> VectorAssembler -> StandardScaler."""
        pipe = features.build_pipeline()
        stages = pipe.getStages()
        assert len(stages) == 4
        assert isinstance(stages[0], StringIndexer)
        assert isinstance(stages[1], OneHotEncoder)
        assert isinstance(stages[2], VectorAssembler)
        assert isinstance(stages[3], StandardScaler)
        # Critical for production streaming/unseen protocols:
        assert stages[0].getHandleInvalid() == "keep"
        assert stages[1].getHandleInvalid() == "keep"

    def test_add_scores_exact_euclidean_and_strict_boundary(self, spark):
        """Check exact Euclidean distance and strict '>' boundary semantics."""
        pts = spark.createDataFrame(
            [
                (0, Vectors.dense([0.0, 0.0])),
                (1, Vectors.dense([3.0, 4.0])),   # exact distance 5.0 from (0,0) if centroid is (0,0)
                (2, Vectors.dense([10.0, 10.0])),
                (3, Vectors.dense([10.0, 10.0])),
            ],
            ["id", "features"],
        )
        km = KMeans(k=2, seed=42, maxIter=20, featuresCol="features").fit(pts)
        centers = km.clusterCenters()

        # Compute exact distance for id=1 against its assigned centroid
        scored_check = scoring.add_scores(pts, km, threshold=0.0).collect()
        by_id = {r["id"]: r for r in scored_check}
        c1 = centers[by_id[1]["cluster"]]
        expected_dist = math.sqrt((3.0 - c1[0]) ** 2 + (4.0 - c1[1]) ** 2)
        assert by_id[1]["anomaly_score"] == pytest.approx(expected_dist, abs=1e-6)

        # Boundary test: score == threshold must NOT flag (strict '>')
        at_boundary = scoring.add_scores(pts, km, threshold=expected_dist).where("id = 1").first()
        assert at_boundary["is_anomaly"] is False

        # Slightly below score MUST flag
        just_below = scoring.add_scores(pts, km, threshold=expected_dist - 1e-5).where("id = 1").first()
        assert just_below["is_anomaly"] is True

        # Infinite threshold flags nothing
        none_flagged = scoring.add_scores(pts, km, threshold=float("inf")).where("is_anomaly").count()
        assert none_flagged == 0

    def test_save_and_load_json_roundtrip(self, spark, tmp_path):
        """Metrics JSON helper serializes and reloads dictionaries losslessly."""
        payload = {"k": 4, "threshold": 2.71828, "f1": 0.91, "train_on": "normal"}
        dest = str(tmp_path / "metrics_json")
        scoring.save_json(spark, payload, dest)
        loaded = scoring.load_json(spark, dest)
        assert loaded == payload


# =============================================================================
# 2. INTEGRATION TESTS
# =============================================================================
class TestIntegrationKMeans:
    """Verify components connect cleanly across storage, modeling, and triage DB."""

    def test_train_save_reload_consistency(self, spark, flows_parquet, tmp_path):
        """Saved PipelineModel + KMeansModel + metrics reload and reproduce exact scores."""
        model_dir = str(tmp_path / "model_reload")
        train_kmeans.main(
            flows=flows_parquet,
            model_dir=model_dir,
            k=3,
            train_on="normal",
            quantile=0.95,
            max_iter=20,
        )

        metrics = scoring.load_json(spark, f"{model_dir}/metrics_json")
        pipe = PipelineModel.load(f"{model_dir}/pipeline")
        km = KMeansModel.load(f"{model_dir}/kmeans")

        assert len(km.clusterCenters()) == 3
        df = features.add_features(spark.read.parquet(flows_parquet))
        scored = scoring.add_scores(pipe.transform(df), km, metrics["threshold"])
        flagged_count = scored.where("is_anomaly").count()
        assert flagged_count == metrics["tp"] + metrics["fp"]

    def test_train_to_score_batch_sqlite_preserves_raw_columns(self, spark, flows_parquet, tmp_path):
        """score_batch must persist un-logged raw sbytes/dur values into SQLite anomalies table."""
        model_dir = str(tmp_path / "model_sb")
        db_file = tmp_path / "triage.db"
        db_url = f"sqlite:///{db_file}"

        train_kmeans.main(
            flows=flows_parquet,
            model_dir=model_dir,
            k=3,
            train_on="normal",
            quantile=0.95,
            max_iter=20,
        )
        score_batch.main(flows=flows_parquet, model_dir=model_dir, db_url=db_url)

        metrics = scoring.load_json(spark, f"{model_dir}/metrics_json")
        with sqlite3.connect(db_file) as con:
            rows = con.execute("SELECT sbytes, anomaly_score, label FROM anomalies").fetchall()

        assert len(rows) == metrics["tp"] + metrics["fp"]
        assert len(rows) > 0
        # Attack rows have raw sbytes ~500,000 (log1p would be ~13.1), proving raw values were kept
        attack_sbytes = [r[0] for r in rows if r[2] == 1]
        assert len(attack_sbytes) > 0
        assert max(attack_sbytes) > 100_000
        assert all(r[1] > metrics["threshold"] for r in rows)


# =============================================================================
# 3. FUNCTIONAL TESTS
# =============================================================================
class TestFunctionalKMeans:
    """Verify behavioral requirements of K-Means anomaly detection and model tuning."""

    def test_normal_profile_separates_attacks(self, spark, flows_parquet, tmp_path):
        """Training on normal traffic must accurately detect out-of-distribution attacks."""
        model_dir = str(tmp_path / "model_sep")
        train_kmeans.main(
            flows=flows_parquet,
            model_dir=model_dir,
            k=3,
            train_on="normal",
            quantile=0.95,
            max_iter=30,
        )
        m = scoring.load_json(spark, f"{model_dir}/metrics_json")
        assert m["tp"] > 0 and m["tn"] > 0
        assert m["recall"] >= 0.90
        assert m["precision"] >= 0.60
        assert m["f1"] >= 0.70

    def test_select_k_tuning_string_and_iterable(self, spark, flows_parquet, tmp_path):
        """select_k works for both comma-separated string and Python iterable inputs."""
        m_str_dir = str(tmp_path / "model_select_str")
        train_kmeans.main(
            flows=flows_parquet,
            model_dir=m_str_dir,
            select_k="2,3,4",
            train_on="normal",
            quantile=0.95,
            max_iter=20,
        )
        m_str = scoring.load_json(spark, f"{m_str_dir}/metrics_json")
        assert m_str["k"] in {2, 3, 4}
        km_str = KMeansModel.load(f"{m_str_dir}/kmeans")
        assert len(km_str.clusterCenters()) == m_str["k"]

        m_list_dir = str(tmp_path / "model_select_list")
        train_kmeans.main(
            flows=flows_parquet,
            model_dir=m_list_dir,
            select_k=[2, 3],
            train_on="normal",
            quantile=0.95,
            max_iter=20,
        )
        m_list = scoring.load_json(spark, f"{m_list_dir}/metrics_json")
        assert m_list["k"] in {2, 3}

    def test_train_on_all_mode(self, spark, flows_parquet, tmp_path):
        """train_on='all' trains across both normal and attack traffic without error."""
        model_dir = str(tmp_path / "model_all")
        train_kmeans.main(
            flows=flows_parquet,
            model_dir=model_dir,
            k=4,
            train_on="all",
            quantile=0.95,
            max_iter=20,
        )
        m = scoring.load_json(spark, f"{model_dir}/metrics_json")
        assert m["train_on"] == "all"
        assert m["tp"] + m["fp"] + m["fn"] + m["tn"] == 510

    def test_quantile_threshold_monotonicity(self, spark, flows_parquet, tmp_path):
        """Higher quantile must yield a higher-or-equal distance threshold and fewer/equal flags."""
        low_dir = str(tmp_path / "model_q50")
        high_dir = str(tmp_path / "model_q99")
        train_kmeans.main(flows=flows_parquet, model_dir=low_dir, k=3, quantile=0.50, max_iter=20)
        train_kmeans.main(flows=flows_parquet, model_dir=high_dir, k=3, quantile=0.99, max_iter=20)

        m_low = scoring.load_json(spark, f"{low_dir}/metrics_json")
        m_high = scoring.load_json(spark, f"{high_dir}/metrics_json")
        assert m_high["threshold"] >= m_low["threshold"]
        assert (m_high["tp"] + m_high["fp"]) <= (m_low["tp"] + m_low["fp"])

    def test_reproducibility_with_fixed_seed(self, spark, flows_parquet, tmp_path):
        """Repeated training runs on identical input produce identical metrics."""
        d1 = str(tmp_path / "run1")
        d2 = str(tmp_path / "run2")
        train_kmeans.main(flows=flows_parquet, model_dir=d1, k=3, quantile=0.95, max_iter=20)
        train_kmeans.main(flows=flows_parquet, model_dir=d2, k=3, quantile=0.95, max_iter=20)
        assert scoring.load_json(spark, f"{d1}/metrics_json") == scoring.load_json(spark, f"{d2}/metrics_json")


# =============================================================================
# 4. END-TO-END TESTS
# =============================================================================
class TestEndToEndKMeans:
    """Full pipeline test: raw dirty CSV -> ingest -> train_kmeans -> score_batch -> SQLite."""

    def test_full_batch_pipeline_e2e(self, spark, tmp_path):
        """Runs Stage 1 (ingest) -> Stage 2 (train_kmeans with tuning) -> Stage 3 (score_batch)."""
        raw_csv = write_raw_unsw_csv(tmp_path / "UNSW-NB15_1.csv", n_normal=360, n_attack=45)
        flows_dir = str(tmp_path / "parquet_flows")
        model_dir = str(tmp_path / "kmeans_model")
        db_file = tmp_path / "e2e_triage.db"
        db_url = f"sqlite:///{db_file}"

        # Stage 1: Raw CSV ingestion & cleaning
        ingest.main(raw=str(raw_csv), out=flows_dir)
        cleaned = spark.read.parquet(flows_dir)
        assert cleaned.count() == 405
        cats = {r["attack_cat"] for r in cleaned.select("attack_cat").distinct().collect()}
        assert "Normal" in cats
        assert "Backdoors" in cats
        assert "Backdoor" not in cats  # singular typo must be normalized

        # Stage 2: Feature pipeline + Silhouette-tuned K-Means
        train_kmeans.main(
            flows=flows_dir,
            model_dir=model_dir,
            select_k="2,3",
            train_on="normal",
            quantile=0.95,
            max_iter=25,
        )
        metrics = scoring.load_json(spark, f"{model_dir}/metrics_json")
        assert metrics["recall"] >= 0.90

        # Stage 3: Batch anomaly scoring into persistent DB
        score_batch.main(flows=flows_dir, model_dir=model_dir, db_url=db_url)
        with sqlite3.connect(db_file) as con:
            count = con.execute("SELECT COUNT(*) FROM anomalies").fetchone()[0]
            backdoors = con.execute("SELECT COUNT(*) FROM anomalies WHERE attack_cat = 'Backdoors'").fetchone()[0]

        assert count == metrics["tp"] + metrics["fp"]
        assert backdoors > 0


# =============================================================================
# 5. ACCEPTANCE TESTS (CP422 TABLE A RUBRIC ENFORCEMENT)
# =============================================================================
class TestAcceptanceRubricKMeans:
    """Strict acceptance gates verifying CP422 Table A grading requirements."""

    def test_rubric_parallel_mllib_and_tuning_artifacts(self, spark, flows_parquet, tmp_path):
        """Table A (6 marks): Parallel Spark MLlib K-Means, tuning, feature indexing, & metrics."""
        model_dir = str(tmp_path / "rubric_model")
        train_kmeans.main(
            flows=flows_parquet,
            model_dir=model_dir,
            select_k="2,3",
            train_on="normal",
            quantile=0.95,
            max_iter=20,
        )
        assert Path(model_dir, "pipeline").is_dir()
        assert Path(model_dir, "kmeans").is_dir()
        assert Path(model_dir, "metrics_json").is_dir()

        m = scoring.load_json(spark, f"{model_dir}/metrics_json")
        required_keys = {"k", "train_on", "quantile", "threshold", "tp", "fp", "fn", "tn", "precision", "recall", "f1"}
        assert required_keys.issubset(m.keys())
        assert 0.0 <= m["precision"] <= 1.0
        assert 0.0 <= m["recall"] <= 1.0
        assert 0.0 <= m["f1"] <= 1.0

    def test_rubric_distributed_execution_no_python_udf_in_scoring(self):
        """Table A (6 marks): Scoring uses native JVM Spark SQL functions, avoiding slow Python UDFs."""
        src = Path(scoring.__file__).read_text(encoding="utf-8")
        assert "udf(" not in src.lower()
        assert "zip_with" in src and "aggregate" in src

    def test_rubric_code_quality_and_documentation(self):
        """Table A (4 marks): Core K-Means modules parse cleanly and include docstrings."""
        repo_root = Path(train_kmeans.__file__).resolve().parent
        for filename in ("train_kmeans.py", "features.py", "scoring.py", "score_batch.py"):
            path = repo_root / filename
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
            assert ast.get_docstring(tree), f"{filename} is missing a module docstring"


# =============================================================================
# 6. ANTAGONISTIC / EDGE-CASE TESTS
# =============================================================================
class TestAntagonisticKMeans:
    """Hostile inputs designed to expose crashes, silent corruption, and boundary bugs."""

    @pytest.mark.parametrize("bad_mode", ["attack", "", "NORMAL", "supervised"])
    def test_rejects_invalid_train_on(self, flows_parquet, tmp_path, bad_mode):
        """Invalid train_on mode must fail fast with ValueError."""
        with pytest.raises(ValueError, match="train_on"):
            train_kmeans.main(flows=flows_parquet, model_dir=str(tmp_path / "m"), train_on=bad_mode)

    def test_rejects_non_integer_select_k(self, flows_parquet, tmp_path):
        """Non-numeric select_k string raises ValueError before launching Spark jobs."""
        with pytest.raises(ValueError):
            train_kmeans.main(flows=flows_parquet, model_dir=str(tmp_path / "m"), select_k="2,not_an_int")

    @pytest.mark.parametrize("bad_quantile", [-0.1, 1.5])
    def test_rejects_out_of_range_quantile(self, flows_parquet, tmp_path, bad_quantile):
        """Quantiles outside [0, 1] must raise an exception rather than producing bogus thresholds."""
        with pytest.raises(Exception):
            train_kmeans.main(flows=flows_parquet, model_dir=str(tmp_path / "m"), k=2, quantile=bad_quantile)

    def test_negative_and_zero_durations_or_bytes_do_not_produce_nan(self, spark):
        """Hostile negative/zero values in dur and LOG_FEATURES must clamp safely without NaN/Inf."""
        df = build_synthetic_flows(spark, n_normal=10, n_attack=0)
        hostile = (
            df.withColumn("dur", F.lit(-5.0))
            .withColumn("sbytes", F.lit(-999))
            .withColumn("dbytes", F.lit(0))
            .withColumn("spkts", F.lit(0))
            .withColumn("dpkts", F.lit(0))
        )
        out = features.add_features(hostile).collect()
        for row in out:
            for col in features.LOG_FEATURES + features.LINEAR_FEATURES:
                val = float(row[col])
                assert math.isfinite(val), f"Non-finite value {val} in column {col}"
                assert val >= 0.0 if col in features.LOG_FEATURES else True

    def test_all_null_feature_row_handled_gracefully(self, spark):
        """A completely NULL flow row must not crash add_features or PipelineModel.transform."""
        train_df = features.add_features(build_synthetic_flows(spark, n_normal=40, n_attack=0))
        pipe = features.build_pipeline().fit(train_df)

        null_row = spark.createDataFrame([tuple(None for _ in train_df.schema.fields)], schema=train_df.schema)
        # Drop derived columns so add_features recreates them from nulls
        base_cols = [c for c in null_row.columns if c not in ("proto_grp", "pkt_rate")]
        transformed = pipe.transform(features.add_features(null_row.select(*base_cols))).first()
        assert transformed["features"] is not None
        assert all(math.isfinite(x) for x in transformed["features"].toArray())

    def test_unseen_categories_at_scoring_time_do_not_crash(self, spark, flows_parquet, tmp_path):
        """Brand-new state/service/proto unseen during training must score cleanly via handleInvalid='keep'."""
        model_dir = str(tmp_path / "model_unseen")
        train_kmeans.main(flows=flows_parquet, model_dir=model_dir, k=3, quantile=0.95, max_iter=15)

        pipe = PipelineModel.load(f"{model_dir}/pipeline")
        km = KMeansModel.load(f"{model_dir}/kmeans")
        thr = scoring.load_json(spark, f"{model_dir}/metrics_json")["threshold"]

        unseen = (
            build_synthetic_flows(spark, n_normal=5, n_attack=0)
            .withColumn("state", F.lit("BRAND_NEW_STATE"))
            .withColumn("service", F.lit("unknown_zero_day_svc"))
            .withColumn("proto", F.lit("sctp"))
        )
        scored = scoring.add_scores(pipe.transform(features.add_features(unseen)), km, thr).collect()
        assert len(scored) == 5
        assert all(math.isfinite(r["anomaly_score"]) for r in scored)

    def test_extreme_traffic_spike_flagged_as_anomaly(self, spark, flows_parquet, tmp_path):
        """Massive volumetric DDoS spike (1e15 bytes) must remain finite and trigger is_anomaly=True."""
        model_dir = str(tmp_path / "model_spike")
        train_kmeans.main(flows=flows_parquet, model_dir=model_dir, k=3, quantile=0.99, max_iter=15)

        pipe = PipelineModel.load(f"{model_dir}/pipeline")
        km = KMeansModel.load(f"{model_dir}/kmeans")
        thr = scoring.load_json(spark, f"{model_dir}/metrics_json")["threshold"]

        spike = (
            build_synthetic_flows(spark, n_normal=2, n_attack=0)
            .withColumn("sbytes", F.lit(10**15))
            .withColumn("spkts", F.lit(10**9))
            .withColumn("dur", F.lit(0.0001))
        )
        res = scoring.add_scores(pipe.transform(features.add_features(spike)), km, thr).collect()
        assert all(math.isfinite(r["anomaly_score"]) and r["is_anomaly"] is True for r in res)

    def test_zero_attack_dataset_avoids_zero_division_in_metrics(self, spark, tmp_path):
        """Dataset with zero attacks (tp=0, fn=0) must yield recall=0.0, f1=0.0 without ZeroDivisionError."""
        normal_only = tmp_path / "normal_only"
        build_synthetic_flows(spark, n_normal=120, n_attack=0).write.mode("overwrite").parquet(str(normal_only))
        model_dir = str(tmp_path / "model_no_atk")

        train_kmeans.main(flows=str(normal_only), model_dir=model_dir, k=2, quantile=0.95, max_iter=15)
        m = scoring.load_json(spark, f"{model_dir}/metrics_json")
        assert m["tp"] == 0 and m["fn"] == 0
        assert m["precision"] == 0.0
        assert m["recall"] == 0.0
        assert m["f1"] == 0.0

    @pytest.mark.xfail(
        strict=False,
        reason="Defect in features.py: Spark F.coalesce/F.greatest do not filter NaN/Infinity; NaN leaks into scores.",
    )
    def test_nan_and_inf_in_numeric_columns_sanitized(self, spark):
        """Antagonistic probe: NaN/Inf in double columns should be sanitized rather than corrupting features."""
        df = build_synthetic_flows(spark, n_normal=4, n_attack=0).withColumn("sload", F.lit(float("nan")))
        out = features.add_features(df).select("sload").collect()
        assert all(math.isfinite(r["sload"]) for r in out)

    @pytest.mark.xfail(
        strict=False,
        reason="Defect in train_kmeans.py: train_on='normal' with 0 normal rows crashes on empty training DataFrame.",
    )
    def test_all_attack_dataset_with_normal_mode_raises_clear_value_error(self, spark, tmp_path):
        """Antagonistic probe: Empty normal split should raise a clear ValueError, not an internal Spark/IndexError."""
        atk_only = tmp_path / "atk_only"
        build_synthetic_flows(spark, n_normal=0, n_attack=30).write.mode("overwrite").parquet(str(atk_only))
        with pytest.raises(ValueError, match="normal"):
            train_kmeans.main(flows=str(atk_only), model_dir=str(tmp_path / "m_empty"), k=2, train_on="normal")
