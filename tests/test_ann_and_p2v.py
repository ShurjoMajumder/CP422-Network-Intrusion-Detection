"""Comprehensive 5-tier + antagonistic test suite for Maaz's ANN and Shurjo's Packet2Vec modules.

Covers:
  - Maaz   : train_ann.py, synthetic_train.py (pipeline, metrics, latency/size budget, NaN/Inf, defect probes)
  - Shurjo : packet2vec (config, common, sinks, FlowAggregator, Stats, MLlib classifiers, v2 model_bundle, plots)
  - Project: CP422 Table A rubric acceptance checks across all repository modules

Attribution: Test cases and assertions were drafted with AI assistance (Gemini)
and verified directly against train_ann.py, synthetic_train.py, and packet2vec/.
"""
from __future__ import annotations

import ast
import json
import sqlite3
import struct
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

import synthetic_train
import train_ann
from packet2vec import common as p2v_common
from packet2vec import config as p2v_config
from packet2vec import model_bundle as p2v_bundle
from packet2vec import parallelpcap as p2v_pp
from packet2vec import sinks as p2v_sinks
from packet2vec import stream as p2v_stream
from packet2vec.classifiers import test as p2v_clf_test
from packet2vec.classifiers import train as p2v_clf_train
from packet2vec.plot import plot as p2v_plot
from tests.conftest import write_raw_unsw_csv


def _write_labeled_ann_csv(path: Path, n_normal: int = 250, n_scan: int = 125, n_dos: int = 125) -> Path:
    """Write a labeled UNSW-NB15-style CSV matching train_ann.FEATURE_COLUMNS."""
    np.random.seed(42)
    X = np.vstack([
        synthetic_train.gen_normal(n_normal),
        synthetic_train.gen_portscan(n_scan),
        synthetic_train.gen_dos(n_dos),
    ])
    y = np.concatenate([np.zeros(n_normal, dtype=int), np.ones(n_scan + n_dos, dtype=int)])
    df = pd.DataFrame(X, columns=train_ann.FEATURE_COLUMNS)
    df["label"] = y
    df.to_csv(path, index=False)
    return path


def _make_dummy_bundle(
    dest: Path,
    *,
    format_version: int = p2v_bundle.FORMAT_VERSION,
    ngram: list[int] = [2],
    vocab_size: int = 32,
    embedding_size: int = 8,
    emb_rows: int | None = None,
) -> Path:
    """Write a minimal valid (or intentionally broken) Packet2Vec v2 bundle on disk."""
    dest.mkdir(parents=True, exist_ok=True)
    # Java CountDictionary binary header: "P2VD", version=1, len(ngram), *ngram, vocab_size
    with open(dest / "dictionary.bin", "wb") as f:
        f.write(b"P2VD")
        f.write(struct.pack("<ii", 1, len(ngram)))
        f.write(struct.pack(f"<{len(ngram)}i", *ngram))
        f.write(struct.pack("<i", vocab_size))
    rows = vocab_size if emb_rows is None else emb_rows
    np.save(dest / "embeddings.npy", np.ones((rows, embedding_size), dtype=np.float32))
    manifest = {
        "format_version": format_version,
        "ngram": list(ngram),
        "ngram_offset": p2v_bundle.NGRAM_OFFSET,
        "vocab_size": vocab_size,
        "embedding_size": embedding_size,
        "classifiers": {"rfc": {"path": "classifiers/rfc", "type": "RandomForestClassificationModel"}},
        "default_classifier": "rfc",
    }
    (dest / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    metrics = {
        "best_f1_threshold": 0.62,
        "pr_table": [
            {"precision": 0.70, "recall": 0.98, "threshold": 0.25},
            {"precision": 0.85, "recall": 0.95, "threshold": 0.45},
            {"precision": 0.95, "recall": 0.80, "threshold": 0.75},
        ],
    }
    (dest / "rfc_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return dest


# =============================================================================
# 1. UNIT TESTS (MAAZ ANN + SHURJO PACKET2VEC)
# =============================================================================
class TestUnitAnnAndP2V:
    """Isolated checks for ANN helpers and Packet2Vec config, helpers, thresholds, and sinks."""

    def test_ann_find_label_column_and_feature_count(self):
        """ANN recognizes standard label column names and expects 20 numeric features."""
        assert len(train_ann.FEATURE_COLUMNS) == 20
        assert train_ann.find_label_column(pd.DataFrame({"dur": [1.0], "label": [0]})) == "label"
        assert train_ann.find_label_column(pd.DataFrame({"dur": [1.0], "Attack": ["DoS"]})) == "Attack"
        assert train_ann.find_label_column(pd.DataFrame({"dur": [1.0], "my_target_col": [1]})) == "my_target_col"

    def test_ann_synthetic_generators_shapes_and_finiteness(self):
        """Synthetic normal, portscan, and DoS generators emit finite 20-column float arrays."""
        for fn in (synthetic_train.gen_normal, synthetic_train.gen_portscan, synthetic_train.gen_dos):
            arr = fn(25)
            assert arr.shape == (25, 20)
            assert np.all(np.isfinite(arr))

    def test_p2v_config_load_defaults_and_spark_path(self):
        """Packet2Vec config normalizes int ngram -> list and builds clean Spark paths."""
        cfg = p2v_config.load("packet2vec/packet2vec_config.yml")
        assert cfg["hyper"]["ngram"] == [2]
        assert cfg["hyper"]["vocab_size"] == 50000
        assert isinstance(cfg["classifiers"], list)
        assert p2v_config.spark_path(cfg, "models", "word2vec").endswith("/models/word2vec")

    def test_p2v_common_natural_sort_and_ip_formatting(self):
        """Natural sort puts 2.pcap before 10.pcap and ip_to_str converts uint32 IPs."""
        names = ["10.pcap", "2.pcap", "1.pcap"]
        assert sorted(names, key=p2v_common.natural_keys) == ["1.pcap", "2.pcap", "10.pcap"]
        assert p2v_pp.ip_to_str((175 << 24) | (45 << 16) | (176 << 8) | 1) == "175.45.176.1"

    def test_p2v_threshold_selection_and_pr_table(self):
        """best_f1_threshold, pr_table, and choose_threshold handle numeric, best_f1, and recall:<r> specs."""
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_score = np.array([0.05, 0.1, 0.15, 0.2, 0.8, 0.85, 0.9, 0.95])
        thr, f1 = p2v_clf_test.best_f1_threshold(y_true, y_score)
        assert 0.2 < thr <= 0.85
        assert f1 == pytest.approx(1.0)
        assert len(p2v_clf_test.pr_table(y_true, y_score)) > 0

        metrics = {
            "best_f1_threshold": 0.62,
            "pr_table": [
                {"precision": 0.7, "recall": 0.98, "threshold": 0.25},
                {"precision": 0.85, "recall": 0.95, "threshold": 0.45},
            ],
        }
        assert p2v_bundle.choose_threshold(metrics, "best_f1") == pytest.approx(0.62)
        assert p2v_bundle.choose_threshold(metrics, "recall:0.95") == pytest.approx(0.45)
        assert p2v_bundle.choose_threshold(metrics, "0.73") == pytest.approx(0.73)


# =============================================================================
# 2. INTEGRATION TESTS
# =============================================================================
class TestIntegrationAnnAndP2V:
    """Verify artifacts, Spark MLlib classifier builders, FlowAggregator, and alert sinks connect cleanly."""

    def test_p2v_flow_aggregator_window_watermark_and_sinks(self, tmp_path):
        """FlowAggregator groups flagged packets by 5-tuple/window and flushes cleanly to JSONL and SQLite."""
        agg = p2v_stream.FlowAggregator(window_seconds=10.0, model_name="unsw_v1")
        src_ip = (175 << 24) | (45 << 16) | (176 << 8) | 1
        dst_ip = (149 << 24) | (171 << 16) | (126 << 8) | 2
        batch = SimpleNamespace(
            size=3,
            ts=np.array([1001.0, 1005.0, 1008.0]),
            proto=np.array([6, 6, 6]),
            src_ip=np.array([src_ip, src_ip, src_ip]),
            src_port=np.array([5555, 5555, 5555]),
            dst_ip=np.array([dst_ip, dst_ip, dst_ip]),
            dst_port=np.array([445, 445, 445]),
            labels=np.array([1, 1, 0]),
        )
        scores = np.array([0.92, 0.80, 0.10])
        flagged = scores >= 0.5
        agg.add(batch, flagged, scores)

        # Before 2x window slack, nothing flushes yet
        assert agg.flush(watermark=1015.0) == []
        # Once watermark reaches w0 + 2*window (1000 + 20 = 1020), window emits 1 aggregated alert
        alerts = agg.flush(watermark=1020.0)
        assert len(alerts) == 1
        a = alerts[0]
        assert a["srcip"] == "175.45.176.1" and a["dstip"] == "149.171.126.2"
        assert a["proto"] == "tcp" and a["n_packets"] == 2
        assert a["max_score"] == pytest.approx(0.92)
        assert a["mean_score"] == pytest.approx(0.86)
        assert a["n_labelled_malicious"] == 2

        jsonl_path = tmp_path / "alerts.jsonl"
        sqlite_path = tmp_path / "p2v_triage.db"
        sinks = p2v_sinks.make_sinks(["console", "jsonl", "sqlite"], {
            "jsonl_path": str(jsonl_path),
            "sqlite_path": str(sqlite_path),
        })
        for s in sinks:
            s.write(alerts)
            s.write(alerts)  # upsert idempotency on SQLite PK
            s.close()

        assert len(jsonl_path.read_text(encoding="utf-8").strip().splitlines()) == 2
        with sqlite3.connect(sqlite_path) as con:
            rows = con.execute("SELECT srcip, n_packets, max_score FROM packet_alerts").fetchall()
        assert len(rows) == 1
        assert rows[0][0] == "175.45.176.1" and rows[0][1] == 2

    def test_p2v_spark_mllib_classifier_builders(self, spark):
        """Packet2Vec builds all 4 Spark MLlib classifiers (rfc, gnb, lr, mlp) and applies class weights."""
        for name in p2v_clf_train.NAMES:
            est = p2v_clf_train.build(name, {}, dim=16, seed=42, weighted=True)
            assert est.getFeaturesCol() == "features"
            assert est.getLabelCol() == "label"
            if name != "mlp":
                assert est.getWeightCol() == "weight"

    def test_p2v_bundle_header_and_metadata_load(self, tmp_path):
        """v2 bundle validates manifest, dictionary.bin header, embeddings shape, and recall threshold."""
        bdir = _make_dummy_bundle(tmp_path / "bundle_ok", ngram=[2], vocab_size=32, embedding_size=8)
        cfg = p2v_config.load(None)
        cfg["hyper"]["ngram"] = [2]
        cfg["hyper"]["vocab_size"] = 32

        assert p2v_bundle.read_dictionary_header(bdir / "dictionary.bin") == ([2], 32)
        b = p2v_bundle.load_bundle(bdir, cfg, classifier="rfc", threshold="recall:0.95", load_model=False)
        assert b.embeddings.shape == (32, 8)
        assert b.threshold == pytest.approx(0.45)

    def test_p2v_plots_generate_valid_png_files(self, tmp_path):
        """ROC and PR plot helpers write non-empty PNG images."""
        y = np.array([0, 0, 0, 1, 1, 1])
        s = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        roc_png = tmp_path / "roc.png"
        pr_png = tmp_path / "pr.png"
        p2v_plot.plot_roc(y, s, roc_png, "rfc")
        p2v_plot.plot_pr(y, s, pr_png, "rfc")
        assert roc_png.stat().st_size > 1000
        assert pr_png.stat().st_size > 1000


# =============================================================================
# 3. FUNCTIONAL & END-TO-END TESTS (MAAZ ANN)
# =============================================================================
class TestFunctionalAndE2EAnn:
    """Verify ANN classification accuracy, artifact export, and streaming latency/footprint budget."""

    def test_train_ann_e2e_pipeline_artifacts_and_stream_latency(self, tmp_path, monkeypatch):
        """Runs train_ann.main() E2E on labeled CSV -> checks accuracy, exported files, size, and latency."""
        data_dir = tmp_path / "ann_data"
        data_dir.mkdir()
        _write_labeled_ann_csv(data_dir / "unsw_labeled.csv", n_normal=250, n_scan=125, n_dos=125)
        out_dir = tmp_path / "ann_out"

        monkeypatch.setattr(
            sys,
            "argv",
            ["train_ann.py", "--data-dir", str(data_dir), "--out-dir", str(out_dir), "--no-cv"],
        )
        pipe, metrics = train_ann.main()

        # Strong separation on normal vs. portscan/DoS
        assert metrics["accuracy"] >= 0.90
        assert metrics["auc"] >= 0.95
        assert metrics["f1"] >= 0.90

        # All expected artifacts exported
        expected = [
            "ann_model.joblib",
            "feature_names.json",
            "scaler_stats.json",
            "model_meta.json",
            "test_metrics.json",
            "test_predictions.csv",
            "infer.py",
        ]
        for fname in expected:
            assert (out_dir / fname).is_file(), f"Missing exported ANN artifact: {fname}"

        # Streaming readiness: compact artifact (<500 KB) and fast batch inference (<0.5s for 1000 flows)
        model_path = out_dir / "ann_model.joblib"
        assert model_path.stat().st_size < 500_000
        loaded = joblib.load(model_path)
        X_bench = synthetic_train.gen_portscan(1000)
        t0 = time.perf_counter()
        probs = loaded.predict_proba(X_bench)[:, 1]
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.5
        assert np.all((probs >= 0.0) & (probs <= 1.0))


# =============================================================================
# 4. ACCEPTANCE TESTS (CP422 TABLE A FULL-REPO CHECKS)
# =============================================================================
class TestAcceptanceProjectRubric:
    """Repo-wide Table A checks: syntax, YAML configs, Java ParallelPcap tests, and Above & Beyond presence."""

    def test_rubric_all_core_python_files_parse_cleanly(self):
        """Table A (4 marks): Every core Python deliverable parses cleanly with valid syntax."""
        repo = Path(train_ann.__file__).resolve().parent
        core_files = [
            "config.py", "schema.py", "ingest.py", "features.py", "scoring.py",
            "train_kmeans.py", "score_batch.py", "db.py", "stream_portscan.py",
            "stream_kmeans.py", "train_ann.py", "synthetic_train.py", "main.py",
            "p2v_databricks.py",
        ]
        for fname in core_files:
            src = (repo / fname).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=fname)
            assert ast.get_docstring(tree), f"{fname} is missing a module docstring"

    def test_rubric_yaml_configs_and_java_parallelpcap_present(self):
        """Verify Databricks/Packet2Vec YAML configs parse and Java ParallelPcap + JUnit tests exist."""
        repo = Path(train_ann.__file__).resolve().parent
        for yml in ("p2v_databricks.yml", "packet2vec/packet2vec_config.yml"):
            parsed = yaml.safe_load((repo / yml).read_text(encoding="utf-8"))
            assert isinstance(parsed, dict) and len(parsed) > 0

        java_root = repo / "java" / "parallelpcap"
        assert (java_root / "pom.xml").is_file()
        assert (java_root / "src/main/java/ca/cp422/parallelpcap/LinkType.java").is_file()
        assert (java_root / "src/test/java/ca/cp422/parallelpcap/ParserTest.java").is_file()
        assert (java_root / "src/test/java/ca/cp422/parallelpcap/PipelineTest.java").is_file()


# =============================================================================
# 5. ANTAGONISTIC / EDGE-CASE TESTS & DEFECT PROBES
# =============================================================================
class TestAntagonisticAnnAndP2V:
    """Hostile inputs and xfail defect probes for train_ann.py and packet2vec/."""

    def test_ann_handles_nan_and_inf_values_via_imputer(self, tmp_path):
        """NaN and +/-Inf values in ANN CSV inputs must be imputed cleanly without crashing training."""
        csv_path = _write_labeled_ann_csv(tmp_path / "dirty_ann.csv", n_normal=100, n_scan=50, n_dos=50)
        df = pd.read_csv(csv_path)
        df.loc[0, "dur"] = np.inf
        df.loc[1, "sbytes"] = -np.inf
        df.loc[2, "rate"] = np.nan
        df.to_csv(csv_path, index=False)

        X, y, _ = train_ann.load_all_data(str(tmp_path))
        pipe = train_ann.build_pipeline(X.shape[1])
        pipe.fit(X, y)
        probs = pipe.predict_proba(X[:5])[:, 1]
        assert np.all(np.isfinite(probs))

    def test_ann_rejects_missing_dir_and_missing_label_col(self, tmp_path):
        """Missing data directory and unlabeled DataFrames raise explicit errors."""
        with pytest.raises(FileNotFoundError):
            train_ann.find_csv_files(str(tmp_path / "nope"))
        with pytest.raises(ValueError, match="label column"):
            train_ann.find_label_column(pd.DataFrame({"a": [1], "b": [2]}))

    def test_p2v_bundle_rejects_incompatible_version_ngram_and_shape(self, tmp_path):
        """load_bundle must reject v1 format, mismatched ngram/vocab_size, and bad embedding shapes."""
        cfg = p2v_config.load(None)
        cfg["hyper"]["ngram"] = [2]
        cfg["hyper"]["vocab_size"] = 32

        # Wrong format version (v1 TF/sklearn bundle)
        v1 = _make_dummy_bundle(tmp_path / "v1", format_version=1)
        with pytest.raises(p2v_bundle.BundleError, match="format"):
            p2v_bundle.load_bundle(v1, cfg, load_model=False)

        # Wrong n-gram size
        bad_ng = _make_dummy_bundle(tmp_path / "bad_ng", ngram=[3])
        with pytest.raises(p2v_bundle.BundleError, match="ngram"):
            p2v_bundle.load_bundle(bad_ng, cfg, load_model=False)

        # Corrupted embeddings shape
        bad_emb = _make_dummy_bundle(tmp_path / "bad_emb", vocab_size=32, emb_rows=10)
        with pytest.raises(p2v_bundle.BundleError, match="shape"):
            p2v_bundle.load_bundle(bad_emb, cfg, load_model=False)

        # Unknown sink & unknown classifier rejected
        with pytest.raises(ValueError, match="unknown sink"):
            p2v_sinks.make_sinks(["kafka"], {})
        with pytest.raises(ValueError, match="unknown classifier"):
            p2v_clf_train.build("xgboost", {}, dim=8, seed=42, weighted=False)

    @pytest.mark.xfail(
        strict=False,
        reason="Defect in train_ann.py: export_inference_script omits '--' prefix on feature flags in infer.py.",
    )
    def test_ann_exported_infer_script_accepts_documented_cli_flags(self, tmp_path):
        """Antagonistic probe: Generated infer.py should accept documented --dur --spkts ... CLI flags."""
        data_dir = tmp_path / "d"
        data_dir.mkdir()
        _write_labeled_ann_csv(data_dir / "train.csv", n_normal=100, n_scan=50, n_dos=50)
        X, y, feat_names = train_ann.load_all_data(str(data_dir))
        pipe = train_ann.build_pipeline(X.shape[1]).fit(X, y)

        out_dir = tmp_path / "out"
        train_ann.export_model(pipe, feat_names, out_dir)
        train_ann.export_inference_script(out_dir, feat_names)

        cmd = [sys.executable, str(out_dir / "infer.py"), "--model", str(out_dir / "ann_model.joblib")]
        for f, val in zip(feat_names, X[0]):
            cmd.extend([f"--{f}", str(float(val))])
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        assert res.returncode in (0, 1), f"infer.py failed CLI parsing: {res.stderr}"
        assert "Probability (anomaly):" in res.stdout

    @pytest.mark.xfail(
        strict=False,
        reason="Defect in train_ann.py: DEFAULT_DATA_DIR holds headerless UNSW-NB15_1..4.csv files, causing find_label_column ValueError.",
    )
    def test_ann_load_all_data_handles_headerless_unsw_csv(self, tmp_path):
        """Antagonistic probe: load_all_data should handle raw headerless UNSW-NB15_1.csv files."""
        write_raw_unsw_csv(tmp_path / "UNSW-NB15_1.csv", n_normal=40, n_attack=10)
        X, y, feats = train_ann.load_all_data(str(tmp_path))
        assert len(y) == 50 and X.shape[0] == 50

    @pytest.mark.xfail(
        strict=False,
        reason="Defect in train_ann.py: compute_metrics calls confusion_matrix(...).ravel() without labels=[0,1], crashing on single-class data.",
    )
    def test_ann_compute_metrics_handles_single_class_batch(self):
        """Antagonistic probe: All-normal evaluation batch should not crash confusion_matrix().ravel()."""
        y_true = np.zeros(10, dtype=int)
        y_pred = np.zeros(10, dtype=int)
        y_prob = np.full(10, 0.05)
        m = train_ann.compute_metrics(y_true, y_pred, y_prob, split_name="single_class")
        assert m["tn"] == 10 and m["tp"] == 0
