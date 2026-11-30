# /// script
# dependencies = [
#   "jpype1>=1.5",
#   "scikit-learn>=1.5",
#   "joblib>=1.4",
#   "pyyaml>=6.0",
# ]
# [tool.databricks.environment]
# environment_version = "6"
# ///
"""Stream packets through every trained packet2vec classifier at once.

Press Run in the Databricks Git folder (no arguments; settings come from p2v_databricks.yml, or $P2V_CONFIG).

Models are loaded from where p2v_databricks.py leaves them:
  1. the model bundle at <out>/models/<model_name> (dictionary, embeddings, every classifier, thresholds), or, if
     there is no bundle yet,
  2. the classifier models under <spark_dir>/models/classifiers/<name>, with the dictionary and embeddings from the
     local working folder or the resume copies under <spark_dir>/artifacts, and thresholds from the classifiers'
     test reports (default 0.5 when none is found).

Input (stream.source in the settings): `replay` streams the held-out test pcaps (or stream.replay_dir); `watch`
processes pcaps as they land in stream.watch_dir. Each packet is featurized once (Java: n-grams -> dictionary ->
mean Word2Vec vector) and scored by every classifier with its own threshold. Flagged packets are grouped per flow per
window into alerts, tagged <model_name>/<classifier>, written to the configured sinks and copied to
<out>/alerts/<model_name>/. With stream.evaluate, running precision/recall is reported per classifier.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_TYPES = {"rfc": "RandomForestClassificationModel", "gnb": "P2VGaussianNBModel",
                 "lr": "LogisticRegressionModel", "mlp": "MultilayerPerceptronClassificationModel"}


def _runner():
    """p2v_databricks.py (next to this file) has the settings, Java and staging helpers."""
    here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    import p2v_databricks

    return p2v_databricks


@dataclass
class Scored:
    name: str
    model: object
    threshold: float
    source: str


@dataclass
class Models:
    dict_path: Path
    embeddings: np.ndarray
    ngram: list[int]
    model_name: str
    classifiers: list[Scored]


def _log(msg: str) -> None:
    print(f"[stream_p2v] {msg}", flush=True)


def load_from_bundle(bundle_path: Path, cfg: dict, names: list[str], threshold) -> Models:
    from packet2vec import model_bundle as mb

    first = mb.load_bundle(bundle_path, cfg, load_model=False)
    available = list(first.manifest["classifiers"])
    wanted = [n for n in names if n in available] or available
    scored = []
    for n in wanted:
        b = mb.load_bundle(bundle_path, cfg, classifier=n, threshold=threshold)
        scored.append(Scored(n, b.classifier, b.threshold, f"bundle {bundle_path}"))
    return Models(first.dict_path, first.embeddings, first.ngram, bundle_path.name, scored)


def load_from_spark_dir(cfg: dict, names: list[str], threshold, model_name: str) -> Models:
    """The phases' own outputs, for when no bundle was saved (e.g. the bundle step failed)."""
    from packet2vec import main as p2v_main
    from packet2vec import model_bundle as mb
    from packet2vec.classifiers.train import load_model, model_path

    working = Path(cfg["working"])
    p2v_main._restore(cfg, "classifiers")  # dictionary + embeddings: local copy, else the resume copies
    dict_path = working / "dict" / "dictionary.bin"
    embeddings = np.load(working / "embeddings_model" / "embeddings.npy").astype(np.float32)
    ngram, vocab = mb.read_dictionary_header(dict_path)
    if embeddings.shape[0] != vocab:
        raise SystemExit(f"embeddings have {embeddings.shape[0]} rows but the dictionary has vocab_size {vocab}")
    scored = []
    for n in names:
        metrics_file = working / f"{n}_metrics.json"
        metrics = json.loads(metrics_file.read_text()) if metrics_file.is_file() else {}
        kind = metrics.get("model_type") or DEFAULT_TYPES.get(n)
        try:
            model = load_model(model_path(cfg, n), kind)
        except Exception as e:
            _log(f"no usable {n} model under {model_path(cfg, n)} ({type(e).__name__}); skipping it")
            continue
        thr = mb.choose_threshold(metrics, threshold) if metrics else 0.5
        if not metrics:
            _log(f"{n}: no test report found, using threshold 0.5")
        scored.append(Scored(n, model, thr, f"spark_dir {model_path(cfg, n)}"))
    if not scored:
        raise SystemExit("no classifier models found; run p2v_databricks.py with mode: run first")
    return Models(dict_path, embeddings, ngram, model_name, scored)


def load_models(s: dict, cfg: dict) -> Models:
    from packet2vec import model_bundle as mb

    bundle_path = Path(cfg["model"]["path"])
    names = list(s["classifiers"])
    threshold = s["model"].get("threshold", "best_f1")
    if mb.bundle_exists(bundle_path):
        try:
            models = load_from_bundle(bundle_path, cfg, names, threshold)
        except mb.BundleError as e:
            raise SystemExit(f"{e}\nThe `hyper` settings must match the ones the model was trained with.")
    else:
        _log(f"no bundle at {bundle_path}; loading the classifier models from {cfg['spark_dir']}")
        models = load_from_spark_dir(cfg, names, threshold, s["model_name"])
    for c in models.classifiers:
        _log(f"{c.name}: {type(c.model).__name__}, threshold {c.threshold:.4g} (from {c.source})")
    return models


def run_stream(models: Models, stream_cfg: dict, sinks: list, sources, labels: dict | None = None) -> dict:
    """Featurizes each batch once and scores it with every classifier. `sources` yields pcap paths (or None for
    stdin). Returns the per-classifier Stats."""
    from packet2vec import parallelpcap as pp
    from packet2vec.classifiers.test import SparkScorer
    from packet2vec.stream import FlowAggregator, Stats

    sf = pp.StreamFeaturizer(str(models.dict_path), models.embeddings, models.ngram)
    if labels:
        sf.set_labeler(labels)
    scorers = {c.name: SparkScorer(c.model) for c in models.classifiers}
    aggs = {c.name: FlowAggregator(stream_cfg["window_seconds"], f"{models.model_name}/{c.name}")
            for c in models.classifiers}
    stats = {c.name: Stats(evaluate=bool(labels)) for c in models.classifiers}
    feat = Stats(evaluate=False)  # featurization only: packets/s and batch time without scoring
    status_every = float(stream_cfg.get("status_seconds", 10))
    last = time.perf_counter()

    def emit(alerts, name):
        if alerts:
            stats[name].alerts += len(alerts)
            for sink in sinks:
                sink.write(alerts)

    def status():
        print(f"[stream_p2v] {feat.packets} packets, {1000 * feat.batch_seconds / max(feat.batches, 1):.0f} ms/batch "
              f"featurizing", flush=True)
        for c in models.classifiers:
            print(f"  {c.name:<4} {stats[c.name].line().replace('[stream] ', '')}", flush=True)

    try:
        for src in sources:
            try:
                if src is None:
                    sf.open_stdin()
                else:
                    sf.open_file(str(src))
                _log(f"reading {src or '<stdin>'}")
                while True:
                    t0 = time.perf_counter()
                    b = sf.next_batch(stream_cfg["batch_packets"], stream_cfg["batch_millis"])
                    if b.size:
                        feat.update(b, np.zeros(b.size, dtype=bool), time.perf_counter() - t0)
                        for c in models.classifiers:
                            t1 = time.perf_counter()
                            score = scorers[c.name](b.features)
                            flagged = score >= c.threshold
                            aggs[c.name].add(b, flagged, score)
                            stats[c.name].update(b, flagged, time.perf_counter() - t1)
                            emit(aggs[c.name].flush(float(b.ts.max())), c.name)
                    if time.perf_counter() - last >= status_every:
                        status()
                        last = time.perf_counter()
                    if b.eof:
                        break
            except Exception as e:  # a bad file must not stop a long-running stream
                if src is None:
                    raise
                _log(f"skipping {src}: {e}")
    except KeyboardInterrupt:
        _log("interrupted")
    finally:
        for c in models.classifiers:
            emit(aggs[c.name].flush(None), c.name)
        sf.close()
        for sink in sinks:
            sink.close()
        _log("final:")
        status()
    return stats


def main() -> None:
    r = _runner()
    s = r.load_settings()
    r.enable_package_import()
    r.setup_java(s["jar"], s["local"], s["jvm_heap"])
    ss = s["stream"]
    if ss["source"] == "replay" and not ss["replay_dir"]:
        r.stage_pcaps(s["pcap_dir"], s["local"], 0, s["test_files"], s["stage_pcaps"])
    if ss["evaluate"]:
        r.stage_labels(s["labels_dir"], s["local"])
    cfg = r.pipeline_config(s)
    models = load_models(s, cfg)

    from packet2vec import stream as st
    from packet2vec.sinks import make_sinks

    if ss["source"] == "watch":
        if not ss["watch_dir"]:
            sys.exit("stream.source is watch but stream.watch_dir is not set")
        sources = st._watch_files(Path(ss["watch_dir"]), ss["idle_exit"])
    elif ss["source"] == "replay":
        replay = str(ss["replay_dir"] or s["local"] / "pcaps_test")
        files = st._replay_files(replay)
        if not files:
            sys.exit(f"no pcaps to replay in {replay}")
        sources = iter(files)
    else:
        sys.exit(f"stream.source must be replay or watch, not {ss['source']!r}")
    (s["local"] / "alerts").mkdir(parents=True, exist_ok=True)
    try:
        run_stream(models, cfg["stream"], make_sinks(cfg["stream"]["sinks"], cfg["stream"]), sources,
                   labels=cfg["labels"] if ss["evaluate"] else None)
    finally:
        r._copy_out(list((s["local"] / "alerts").glob("*")), s["out"] / "alerts" / s["model_name"], "alerts")


if __name__ == "__main__":
    main()
