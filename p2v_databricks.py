# /// script
# dependencies = [
#   "jpype1>=1.5",
#   "tensorflow>=2.16",
#   "scikit-learn>=1.5",
#   "h5py>=3.11",
#   "joblib>=1.4",
#   "pyyaml>=6.0",
# ]
# [tool.databricks.environment]
# environment_version = "6"
# ///
"""Run the packet2vec pipeline on Databricks (serverless or classic) from the Git folder, without a notebook.

Open this file in the Git folder and press Run: the arguments then come from p2v_databricks.args (edit that file)
or $P2V_ARGS. As a "Python script" job task, pass them as the task's parameters instead.

  p2v_databricks.py run     [--train-files 4] [--test-files 2] [--num-steps 100001] [--model-name unsw_v1]
  p2v_databricks.py stream  [--model-name unsw_v1] [--watch /Volumes/.../incoming] [--evaluate]
  p2v_databricks.py export  [--model-name unsw_v1]

What it does:
  1. Finds the JVM (JAVA_HOME, else /usr/lib/jvm) and the jar (--jar, default <volume>/p2v/parallelpcap.jar).
  2. Copies a subset of pcaps (even files to train, odd files to test, as in the paper) and the UNSW-NB15 ground
     truth from the Volume to local disk. h5py, numpy memory-maps and SQLite need local disk, not /Volumes.
  3. Runs `python -m packet2vec ...` with a generated config.
  4. Copies the model bundle, reports and alerts back to <volume>/p2v/, because local disk is wiped when the
     compute stops.

Every path can be overridden on the command line; run with --help to see them.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import shlex
import shutil
import sys
from pathlib import Path

DEFAULT_VOLUME = os.environ.get("IDS_P2V_VOLUME", "/Volumes/workspace/default/cp422-unsw-nb15")
DATASET = "raw/unsw/UNSW-NB15 dataset"
ARGS_FILE = "p2v_databricks.args"


def script_dir() -> Path:
    """Folder of this script. `__file__` may be missing when Databricks runs the file in an IPython kernel."""
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return Path.cwd()


def _in_kernel() -> bool:
    return "ipykernel" in sys.modules or Path(sys.argv[0]).name.endswith("ipykernel_launcher.py")


def default_argv() -> list[str]:
    """Arguments to use when none are given on a real command line.

    Pressing Run in a Databricks Git folder starts the file in an IPython kernel, whose own arguments
    (-f connection.json) are not ours. In that case, and when no arguments are given at all, the arguments
    come from $P2V_ARGS, else from p2v_databricks.args next to this script (# starts a comment), else none.
    """
    if not _in_kernel() and len(sys.argv) > 1:
        return sys.argv[1:]
    if os.environ.get("P2V_ARGS"):
        return shlex.split(os.environ["P2V_ARGS"])
    f = script_dir() / ARGS_FILE
    if f.is_file():
        lines = [ln.split("#", 1)[0] for ln in f.read_text().splitlines()]
        return shlex.split(" ".join(lines))
    return []


def log(msg: str) -> None:
    print(f"[p2v_databricks] {msg}", flush=True)


def natural(s: str):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", s)]


def setup_java(jar: Path, local: Path) -> None:
    if not os.environ.get("JAVA_HOME"):
        hits = sorted(glob.glob("/usr/lib/jvm/*/lib/server/libjvm.so") + glob.glob("/usr/lib/jvm/*/jre/lib/*/server/libjvm.so"))
        if hits:
            os.environ["JAVA_HOME"] = re.split(r"/(?:jre/)?lib/", hits[-1])[0]
        java = shutil.which("java")
        if not os.environ.get("JAVA_HOME") and java:
            os.environ["JAVA_HOME"] = str(Path(os.path.realpath(java)).parent.parent)
    log(f"JAVA_HOME={os.environ.get('JAVA_HOME', '(not set; JPype will search)')}")
    if not jar.is_file():
        sys.exit(f"jar not found at {jar}. Build it locally with `mvn -f java/parallelpcap/pom.xml package` and "
                 f"upload java/parallelpcap/target/parallelpcap.jar there (or pass --jar).")
    local_jar = local / "parallelpcap.jar"
    local.mkdir(parents=True, exist_ok=True)
    shutil.copy2(jar, local_jar)
    os.environ["PARALLELPCAP_JAR"] = str(local_jar)


def _copy_if_changed(src: Path, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return
    log(f"copying {src} -> {dst}")
    shutil.copyfile(src, dst)


def _unique_name(p: Path, root: Path) -> str:
    """'pcaps 22-1-2015/1.pcap' -> 'pcaps_22-1-2015_1.pcap', so files from both capture days keep distinct names."""
    rel = p.relative_to(root)
    return re.sub(r"[^A-Za-z0-9._-]+", "_", "_".join(rel.parts))


def stage(pcap_dir: Path, labels_dir: Path, local: Path, n_train: int, n_test: int) -> None:
    pcaps = sorted((p for p in pcap_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".pcap", ".cap")),
                   key=lambda p: natural(str(p.relative_to(pcap_dir))))
    if not pcaps:
        sys.exit(f"no .pcap files under {pcap_dir}")
    train, test = pcaps[0::2][:n_train], pcaps[1::2][:n_test]
    log(f"{len(pcaps)} pcaps found; staging {len(train)} for training, {len(test)} for testing")
    for split, files in (("pcaps_train", train), ("pcaps_test", test)):
        if not files:
            continue
        d = local / split
        if d.exists():
            for old in d.iterdir():  # keep the split exactly as requested on re-runs
                if old.name not in {_unique_name(f, pcap_dir) for f in files}:
                    old.unlink()
        d.mkdir(parents=True, exist_ok=True)
        for f in files:
            _copy_if_changed(f, d / _unique_name(f, pcap_dir))
    lab = local / "labels"
    lab.mkdir(parents=True, exist_ok=True)
    if not labels_dir.is_dir():
        sys.exit(f"labels folder {labels_dir} not found (pass --labels-dir)")
    found = [p for p in labels_dir.iterdir() if re.fullmatch(r"(?i)UNSW-NB15_(\d+|GT)\.csv", p.name)]
    if not found:
        sys.exit(f"no UNSW-NB15_1..4.csv / UNSW-NB15_GT.csv in {labels_dir}")
    for f in found:
        _copy_if_changed(f, lab / f.name)


def write_config(a, local: Path) -> Path:
    cfg = f"""working: {local}/output
train_data: {local}/pcaps_train
test_data: {local}/pcaps_test
labels: {{kind: unsw, path: {local}/labels}}
options: {{threads: {a.threads}, debug: {str(a.debug).lower()}}}
hyper: {{ngram: [{','.join(str(n) for n in a.ngram)}], vocab_size: {a.vocab_size}, num_steps: {a.num_steps}}}
classifiers: [{', '.join(a.classifiers)}]
model: {{path: {local}/models/{a.model_name}, save_to: {local}/models/{a.model_name}, classifier: {a.classifier}}}
stream: {{sinks: [{', '.join(a.sinks)}], jsonl_path: {local}/alerts/alerts.jsonl,
          sqlite_path: {local}/alerts/ids_triage.db, window_seconds: {a.window_seconds}}}
"""
    path = local / "p2v_databricks.yml"
    path.write_text(cfg)
    return path


def publish(local: Path, out: Path, model_name: str) -> None:
    bundle = local / "models" / model_name
    if bundle.is_dir():
        dest = out / "models" / model_name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(bundle, dest)
        log(f"model bundle -> {dest}")
    reports = out / "reports" / model_name
    reports.mkdir(parents=True, exist_ok=True)
    work = local / "output"
    for f in list(work.glob("*_test_report.txt")) + list(work.glob("*_metrics.json")) + list(work.glob("plots/*.png")):
        shutil.copy2(f, reports / f.name)
    for f in sorted(reports.glob("*_test_report.txt")):
        print(f.read_text(), flush=True)
    log(f"reports -> {reports}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "stream", "export"], nargs="?", default="run")
    ap.add_argument("--volume", default=DEFAULT_VOLUME, help="Unity Catalog volume root")
    ap.add_argument("--pcap-dir", help=f"default: <volume>/{DATASET}/pcap files")
    ap.add_argument("--labels-dir", help=f"default: <volume>/{DATASET}/CSV Files")
    ap.add_argument("--jar", help="default: <volume>/p2v/parallelpcap.jar")
    ap.add_argument("--out", help="where bundles, reports and alerts are copied; default: <volume>/p2v")
    ap.add_argument("--local", default="/tmp/p2v_work", help="local working directory")
    ap.add_argument("--train-files", type=int, default=4)
    ap.add_argument("--test-files", type=int, default=2)
    ap.add_argument("--model-name", default="unsw_v1")
    ap.add_argument("--ngram", type=int, nargs="+", default=[2])
    ap.add_argument("--vocab-size", type=int, default=50000)
    ap.add_argument("--num-steps", type=int, default=100001, help="word2vec steps per training file")
    ap.add_argument("--classifiers", nargs="+", default=["rfc", "gnb"])
    ap.add_argument("--classifier", default="rfc", help="classifier used by stream")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--xmx", default=os.environ.get("P2V_JVM_XMX", "4g"), help="JVM heap")
    ap.add_argument("--debug", action="store_true")
    # stream options
    ap.add_argument("--watch", help="stream: process pcaps as they land in this folder (instead of replaying test)")
    ap.add_argument("--replay", help="stream: pcaps to replay (default: the staged test pcaps)")
    ap.add_argument("--evaluate", action="store_true", help="stream: report precision/recall against the labels")
    ap.add_argument("--threshold", help="stream: number, best_f1, or recall:<r>")
    ap.add_argument("--sinks", nargs="+", default=["console", "jsonl", "sqlite"])
    ap.add_argument("--window-seconds", type=float, default=10)
    ap.add_argument("--idle-exit", type=float, help="watch: stop after this many idle seconds")
    if argv is None:
        argv = default_argv()
        log(f"arguments: {' '.join(argv) or '(defaults)'}")
    a = ap.parse_args(argv)

    vol = Path(a.volume)
    pcap_dir = Path(a.pcap_dir or vol / DATASET / "pcap files")
    labels_dir = Path(a.labels_dir or vol / DATASET / "CSV Files")
    out = Path(a.out or vol / "p2v")
    local = Path(a.local)
    os.environ["P2V_JVM_XMX"] = a.xmx

    setup_java(Path(a.jar or vol / "p2v" / "parallelpcap.jar"), local)
    sys.path.insert(0, str(script_dir()))
    from packet2vec.main import main as p2v_main

    if a.mode == "run":
        stage(pcap_dir, labels_dir, local, a.train_files, a.test_files)
    elif a.mode == "stream" and not (a.watch or a.replay):
        stage(pcap_dir, labels_dir, local, 0, a.test_files)  # replay the held-out test pcaps
    elif a.mode == "stream" and a.evaluate:
        stage(pcap_dir, labels_dir, local, 0, 0)
    config = write_config(a, local)

    if a.mode == "run":
        p2v_main(["run", "-c", str(config)])
        publish(local, out, a.model_name)
    elif a.mode == "export":
        p2v_main(["export", "-c", str(config)])
        publish(local, out, a.model_name)
    else:
        src = out / "models" / a.model_name
        if not src.is_dir():
            sys.exit(f"no model bundle at {src}; run `p2v_databricks.py run` first")
        dest = local / "models" / a.model_name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
        (local / "alerts").mkdir(parents=True, exist_ok=True)
        args = ["stream", "-c", str(config), "--startup", "load"]
        if a.watch:
            args += ["--watch", a.watch]
            if a.idle_exit:
                args += ["--idle-exit", str(a.idle_exit)]
        else:
            args += ["--replay", a.replay or str(local / "pcaps_test")]
        if a.evaluate:
            args.append("--evaluate")
        if a.threshold:
            args += ["--threshold", a.threshold]
        try:
            p2v_main(args)
        finally:
            alerts = out / "alerts" / a.model_name
            alerts.mkdir(parents=True, exist_ok=True)
            for f in (local / "alerts").glob("*"):
                shutil.copy2(f, alerts / f.name)
            log(f"alerts -> {alerts}")


if __name__ == "__main__":
    main()
