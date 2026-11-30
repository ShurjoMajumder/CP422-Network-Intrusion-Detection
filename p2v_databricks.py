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
"""Run the packet2vec pipeline on Databricks (serverless or classic) from the Git folder, without a notebook.

Edit p2v_databricks.yml (next to this file), then press Run. Command-line arguments are ignored; the settings file
can be moved with the P2V_CONFIG environment variable.

What it does:
  1. Finds the JVM (JAVA_HOME, /usr/lib/jvm, or `java` on the PATH) and the jar (default <volume>/p2v/parallelpcap.jar).
  2. Picks a subset of pcaps (even files to train, odd files to test, as in the paper) and links them from the
     Volume into local folders (stage_pcaps: copy copies them instead). The UNSW-NB15 ground truth is read from
     the Volume directly. Tokens go straight from Java to Parquet, so nothing large is written to local disk.
  3. Runs the requested mode: run (train + test + save bundle), stream (classify with a saved bundle), or export.
     Java tokenizes on local disk; the packet tables and Spark MLlib models (Word2Vec, classifiers) live under
     spark_dir on the Volume, because serverless Spark cannot read the driver's local disk. The bundle is saved
     straight to <volume>/p2v/models/<model_name>.
  4. Copies the reports and alerts back to <volume>/p2v/, because local disk is wiped when the compute stops.
"""
from __future__ import annotations

import copy
import glob
import os
import re
import shutil
import sys
from pathlib import Path

import yaml

SETTINGS_FILE = "p2v_databricks.yml"
DATASET = "raw/unsw/UNSW-NB15 dataset"

# Defaults for every setting; p2v_databricks.yml only needs the ones you change.
DEFAULTS: dict = {
    "mode": "run",                      # run | stream | export
    "start_at": "tokens",               # run: tokens | embeddings | features | classifiers (reuse earlier outputs)
    "volume": "/Volumes/workspace/default/cp422-unsw-nb15",
    "pcap_dir": None,                   # default <volume>/raw/unsw/UNSW-NB15 dataset/pcap files
    "labels_dir": None,                 # default <volume>/raw/unsw/UNSW-NB15 dataset/CSV Files
    "jar": None,                        # default <volume>/p2v/parallelpcap.jar
    "out": None,                        # default <volume>/p2v
    "spark_dir": None,                  # Parquet tables + Spark models; default <out>/spark/<model_name>
    "local": "/tmp/p2v_work",
    "stage_pcaps": "link",              # link: symlink the chosen pcaps from the Volume (no local disk) | copy
    "jvm_heap": "4g",
    "threads": None,                    # default: all cores
    "train_files": 4,
    "test_files": 2,
    "model_name": "unsw_v1",
    "debug": False,
    # Passed through to the packet2vec pipeline (same keys as packet2vec/packet2vec_config.yml).
    "hyper": {"ngram": 2, "vocab_size": 50000, "embedding_size": 128, "skip_window": 1, "max_iter": 1,
              "w2v_partitions": 4, "w2v_sample": 1.0},
    "classifiers": ["rfc", "gnb"],
    "classifier_params": {},            # e.g. {rfc: {numTrees: 100, maxDepth: 12}}
    "class_weight": "none",             # none | balanced
    "model": {"classifier": "rfc", "threshold": "best_f1"},
    "stream": {
        "source": "replay",             # replay (staged test pcaps, or replay_dir) | watch
        "replay_dir": None,
        "watch_dir": None,              # e.g. /Volumes/workspace/default/cp422-unsw-nb15/p2v/incoming
        "idle_exit": None,              # watch: stop after this many seconds without new files
        "evaluate": True,               # label packets and report precision/recall
        "sinks": ["console", "jsonl", "sqlite"],
        "window_seconds": 10,
        "batch_packets": 4096,
        "batch_millis": 500,
        "status_seconds": 10,
    },
}
STREAM_RUNNER_KEYS = ("source", "replay_dir", "watch_dir", "idle_exit", "evaluate")


def log(msg: str) -> None:
    print(f"[p2v_databricks] {msg}", flush=True)


def script_dir() -> Path:
    """Folder of this script. `__file__` may be missing when Databricks runs the file in an IPython kernel."""
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return Path.cwd()


def enable_package_import() -> None:
    """Makes the repo's packet2vec package importable.

    Pressing Run in a Databricks Git folder executes this file in a long-lived IPython kernel. That kernel can hold a
    stale directory listing for the repo folder (for example from before a Git pull added packet2vec/), so the
    import cache is cleared after putting the repo folder first on sys.path.
    """
    import importlib

    root = script_dir()
    if not (root / "packet2vec" / "__init__.py").is_file():
        sys.exit(f"{root / 'packet2vec'} not found. p2v_databricks.py must sit at the repo root next to the "
                 "packet2vec/ folder; pull the latest code into the Git folder.")
    if str(root) in sys.path:
        sys.path.remove(str(root))
    sys.path.insert(0, str(root))
    for name in [m for m in sys.modules if m == "packet2vec" or m.startswith("packet2vec.")]:
        del sys.modules[name]  # drop modules left over from an earlier Run in the same kernel
    importlib.invalidate_caches()
    import packet2vec  # noqa: F401  (fail here, with the path in the message, rather than mid-run)

    log(f"packet2vec from {Path(packet2vec.__file__).parent}")
    check_modules(root)


# Every module a run can need, imported up front so a missing file fails in seconds, not after the tokens phase.
PIPELINE_MODULES = ["packet2vec.parallelpcap", "packet2vec.config", "packet2vec.common", "packet2vec.main",
                    "packet2vec.spark", "packet2vec.pcaps.process", "packet2vec.pcaps.packets",
                    "packet2vec.pcaps.features", "packet2vec.embeddings.train", "packet2vec.classifiers.train",
                    "packet2vec.classifiers.test", "packet2vec.plot.plot", "packet2vec.model_bundle",
                    "packet2vec.stream", "packet2vec.sinks"]
THIRD_PARTY = ["jpype", "numpy", "pandas", "pyarrow", "pyspark", "sklearn", "joblib", "yaml", "matplotlib"]


def check_modules(root: Path) -> None:
    import importlib
    import importlib.util
    import traceback

    missing = [m for m in THIRD_PARTY if importlib.util.find_spec(m) is None]
    if missing:
        sys.exit(f"missing Python packages: {', '.join(missing)}. Add them to the serverless environment "
                 "(Environment panel -> Dependencies) and run again.")
    for name in PIPELINE_MODULES:
        try:
            importlib.import_module(name)
        except Exception:
            traceback.print_exc()
            pkg = root / "packet2vec"
            listing = "\n".join(f"  {p.relative_to(root)}" for p in sorted(pkg.rglob("*"))
                                if "__pycache__" not in p.parts)
            sys.exit(f"could not import {name}. Python sees these files under {pkg}:\n{listing}\n"
                     "If files are missing, pull the latest code into the Git folder.")
    log(f"checked {len(PIPELINE_MODULES)} pipeline modules and {len(THIRD_PARTY)} packages")


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_settings() -> dict:
    path = Path(os.environ.get("P2V_CONFIG") or script_dir() / SETTINGS_FILE)
    if path.is_file():
        user = yaml.safe_load(path.read_text()) or {}
        log(f"settings: {path}")
    else:
        user = {}
        log(f"settings: {path} not found, using defaults")
    unknown = set(user) - set(DEFAULTS)
    unknown |= {f"stream.{k}" for k in (user.get("stream") or {}) if k not in DEFAULTS["stream"]}
    if unknown:
        sys.exit(f"unknown setting(s) in {path}: {', '.join(sorted(unknown))}")
    s = _merge(DEFAULTS, user)
    if s["mode"] not in ("run", "stream", "export"):
        sys.exit(f"mode must be run, stream or export, not {s['mode']!r}")
    if s["start_at"] not in ("tokens", "embeddings", "features", "classifiers"):
        sys.exit(f"start_at must be tokens, embeddings, features or classifiers, not {s['start_at']!r}")
    vol = Path(s["volume"])
    s["pcap_dir"] = Path(s["pcap_dir"] or vol / DATASET / "pcap files")
    s["labels_dir"] = Path(s["labels_dir"] or vol / DATASET / "CSV Files")
    s["jar"] = Path(s["jar"] or vol / "p2v" / "parallelpcap.jar")
    s["out"] = Path(s["out"] or vol / "p2v")
    s["spark_dir"] = Path(s["spark_dir"] or s["out"] / "spark" / s["model_name"])
    s["local"] = Path(s["local"])
    s["threads"] = int(s["threads"] or os.cpu_count() or 1)
    return s


def natural(s: str):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", s)]


def setup_java(jar: Path, local: Path, heap: str) -> None:
    if not os.environ.get("JAVA_HOME"):
        hits = sorted(glob.glob("/usr/lib/jvm/*/lib/server/libjvm.so")
                      + glob.glob("/usr/lib/jvm/*/jre/lib/*/server/libjvm.so"))
        if hits:
            os.environ["JAVA_HOME"] = re.split(r"/(?:jre/)?lib/", hits[-1])[0]
        java = shutil.which("java")
        if not os.environ.get("JAVA_HOME") and java:
            os.environ["JAVA_HOME"] = str(Path(os.path.realpath(java)).parent.parent)
    log(f"JAVA_HOME={os.environ.get('JAVA_HOME', '(not set; JPype will search)')}")
    if not jar.is_file():
        sys.exit(f"jar not found at {jar}. Build it locally with `mvn -f java/parallelpcap/pom.xml package` and "
                 f"upload java/parallelpcap/target/parallelpcap.jar there (or set `jar:` in {SETTINGS_FILE}).")
    local.mkdir(parents=True, exist_ok=True)
    local_jar = local / "parallelpcap.jar"
    shutil.copyfile(jar, local_jar)
    os.environ["PARALLELPCAP_JAR"] = str(local_jar)
    os.environ["P2V_JVM_XMX"] = str(heap)


def _copy_if_changed(src: Path, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return
    log(f"copying {src} -> {dst}")
    shutil.copyfile(src, dst)


def _unique_name(p: Path, root: Path) -> str:
    """'pcaps 22-1-2015/1.pcap' -> 'pcaps_22-1-2015_1.pcap', so files from both capture days keep distinct names."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", "_".join(p.relative_to(root).parts))


def _link_or_copy(src: Path, dst: Path, how: str) -> None:
    if how == "link":
        src = src.absolute()  # a relative target would resolve against the link's own folder
        if dst.is_symlink() and Path(os.readlink(dst)) == src:
            return
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        try:
            dst.symlink_to(src)
            return
        except OSError as e:
            log(f"cannot symlink {src} ({e}); copying instead")
    elif dst.is_symlink():  # switching from link to copy
        dst.unlink()
    _copy_if_changed(src, dst)


def stage_pcaps(pcap_dir: Path, local: Path, n_train: int, n_test: int, how: str = "link") -> None:
    if not pcap_dir.is_dir():
        sys.exit(f"pcap folder {pcap_dir} not found (set `pcap_dir:` in {SETTINGS_FILE})")
    pcaps = sorted((p for p in pcap_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".pcap", ".cap")),
                   key=lambda p: natural(str(p.relative_to(pcap_dir))))
    if not pcaps:
        sys.exit(f"no .pcap files under {pcap_dir}")
    train, test = pcaps[0::2][:n_train], pcaps[1::2][:n_test]
    log(f"{len(pcaps)} pcaps found; using {len(train)} for training, {len(test)} for testing ({how})")
    for split, files in (("pcaps_train", train), ("pcaps_test", test)):
        if not files:
            continue
        d = local / split
        d.mkdir(parents=True, exist_ok=True)
        wanted = {_unique_name(f, pcap_dir) for f in files}
        for old in d.iterdir():  # keep the split exactly as configured on re-runs
            if old.name not in wanted:
                old.unlink()
        for f in files:
            _link_or_copy(f, d / _unique_name(f, pcap_dir), how)


def stage_labels(labels_dir: Path, local: Path) -> None:
    """Checks the ground truth exists; the Java labeler reads it from the Volume directly."""
    if not labels_dir.is_dir():
        sys.exit(f"labels folder {labels_dir} not found (set `labels_dir:` in {SETTINGS_FILE})")
    found = [p for p in labels_dir.iterdir() if re.fullmatch(r"(?i)UNSW-NB15_(\d+|GT)\.csv", p.name)]
    if not found:
        sys.exit(f"no UNSW-NB15_1..4.csv / UNSW-NB15_GT.csv in {labels_dir}")


def pipeline_config(s: dict) -> dict:
    """The packet2vec config for this run (also written to <local>/p2v_config.yml for reference)."""
    from packet2vec import config as p2v_config

    local = s["local"]
    bundle = str(s["out"] / "models" / s["model_name"])
    stream = {k: v for k, v in s["stream"].items() if k not in STREAM_RUNNER_KEYS}
    stream.update(jsonl_path=str(local / "alerts" / "alerts.jsonl"),
                  sqlite_path=str(local / "alerts" / "ids_triage.db"))
    cfg = {
        "working": str(local / "output"),
        "spark_dir": str(s["spark_dir"]),
        "train_data": str(local / "pcaps_train"),
        "test_data": str(local / "pcaps_test"),
        "labels": {"kind": "unsw", "path": str(s["labels_dir"])},
        "options": {"threads": s["threads"], "debug": bool(s["debug"])},
        "hyper": s["hyper"],
        "classifiers": s["classifiers"],
        "class_weight": s["class_weight"],
        "model": {**s["model"], "path": bundle, "save_to": bundle, "startup": "load"},
        "stream": stream,
    }
    path = local / "p2v_config.yml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    loaded = p2v_config.load(str(path))
    for name, params in (s["classifier_params"] or {}).items():  # merge per classifier over the pipeline defaults
        loaded["classifier_params"][name] = {**loaded["classifier_params"].get(name, {}), **(params or {})}
    return loaded


def _copy_out(files, dest_dir: Path, what: str) -> None:
    """Best-effort copy of local outputs to the Volume for browsing. The /Volumes mount on serverless can refuse
    writes, so a failure here is a warning, not an error: the bundle and Spark data are written through Spark."""
    from packet2vec.common import replace_file

    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            replace_file(f, dest_dir / f.name)
        log(f"{what} -> {dest_dir}")
    except OSError as e:
        log(f"warning: could not copy {what} to {dest_dir} ({e}); they are still under the local working folder")


def publish(local: Path, out: Path, model_name: str) -> None:
    log(f"model bundle -> {out / 'models' / model_name}")
    work = local / "output"
    files = list(work.glob("*_test_report.txt")) + list(work.glob("*_metrics.json")) + list(work.glob("plots/*.png"))
    for f in sorted(work.glob("*_test_report.txt")):
        print(f.read_text(), flush=True)
    _copy_out(files, out / "reports" / model_name, "reports")


def do_stream(s: dict, cfg: dict) -> None:
    from packet2vec import model_bundle as mb
    from packet2vec import stream as st
    from packet2vec.sinks import make_sinks

    src = Path(cfg["model"]["path"])
    if not mb.bundle_exists(src):
        sys.exit(f"no model bundle at {src}; run with `mode: run` first")
    (s["local"] / "alerts").mkdir(parents=True, exist_ok=True)
    try:
        bundle = mb.load_bundle(src, cfg)
    except mb.BundleError as e:
        sys.exit(f"{e}\nThe `hyper` settings in {SETTINGS_FILE} must match the ones the model was trained with.")

    ss = s["stream"]
    if ss["source"] == "watch":
        if not ss["watch_dir"]:
            sys.exit(f"stream.source is watch but stream.watch_dir is not set in {SETTINGS_FILE}")
        kwargs = {"watch": str(ss["watch_dir"]), "idle_exit": ss["idle_exit"]}
    elif ss["source"] == "replay":
        kwargs = {"replay": str(ss["replay_dir"] or s["local"] / "pcaps_test")}
    else:
        sys.exit(f"stream.source must be replay or watch, not {ss['source']!r}")
    try:
        st.run(bundle, cfg["stream"], make_sinks(cfg["stream"]["sinks"], cfg["stream"]),
               labels=cfg["labels"] if ss["evaluate"] else None, **kwargs)
    finally:
        _copy_out(list((s["local"] / "alerts").glob("*")), s["out"] / "alerts" / s["model_name"], "alerts")


def main() -> None:
    s = load_settings()
    log(f"mode: {s['mode']}")
    enable_package_import()
    setup_java(s["jar"], s["local"], s["jvm_heap"])

    ss = s["stream"]
    if s["mode"] == "run" and s["start_at"] == "tokens":
        stage_pcaps(s["pcap_dir"], s["local"], s["train_files"], s["test_files"], s["stage_pcaps"])
        stage_labels(s["labels_dir"], s["local"])
    elif s["mode"] == "stream":
        if ss["source"] == "replay" and not ss["replay_dir"]:
            stage_pcaps(s["pcap_dir"], s["local"], 0, s["test_files"], s["stage_pcaps"])
        if ss["evaluate"]:
            stage_labels(s["labels_dir"], s["local"])
    cfg = pipeline_config(s)

    from packet2vec.common import timer
    from packet2vec.main import save_model, train_all

    with timer(s["mode"]):
        if s["mode"] == "run":
            train_all(cfg, s["start_at"])
            save_model(cfg, cfg["model"]["save_to"])
            publish(s["local"], s["out"], s["model_name"])
        elif s["mode"] == "export":
            from packet2vec.main import _restore

            _restore(cfg, "classifiers")  # dictionary + embeddings, if this compute no longer has them locally
            save_model(cfg, cfg["model"]["save_to"])
            publish(s["local"], s["out"], s["model_name"])
        else:
            do_stream(s, cfg)


if __name__ == "__main__":
    main()
