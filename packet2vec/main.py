"""packet2vec command line (port of the original main.py, plus `export` and `stream`).

  python -m packet2vec run          -c CONFIG [--save-model DIR]   tokens -> embeddings -> features -> classifiers
  python -m packet2vec tokens       -c CONFIG                      Alg. 1-2: dictionary + integer files (Java)
  python -m packet2vec embeddings   -c CONFIG                      Alg. 3: word2vec (TensorFlow)
  python -m packet2vec features     -c CONFIG                      Alg. 4: feature + label files
  python -m packet2vec classifiers  -c CONFIG [--save-model DIR]   Alg. 5 + test report
  python -m packet2vec export       -c CONFIG [--model DIR]        bundle an existing working dir, no retraining
  python -m packet2vec stream       -c CONFIG (--stdin | --watch DIR | --replay PATTERN) [--model DIR]
                                    [--startup load|train|auto] [--evaluate] [--realtime] [--sinks console,sqlite]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from packet2vec import config as cfgmod
from packet2vec.common import timer

MODES = ["run", "tokens", "embeddings", "features", "classifiers", "export", "stream"]


def tokens(cfg: dict) -> None:
    from packet2vec.pcaps import process as pp

    h = cfg["hyper"]
    pp.main(cfg["train_data"], cfg["working"], num_threads=cfg["options"]["threads"], ngram=h["ngram"],
            vocab_size=h["vocab_size"], debug=cfg["options"]["debug"])


def embeddings(cfg: dict) -> None:
    from packet2vec.embeddings import train as te

    h = cfg["hyper"]
    if cfg.get("embeddings"):
        te.update(cfg["working"], cfg["embeddings"], cfg["working"], h["vocab_size"], h)
    else:
        te.create(cfg["working"], cfg["working"], h["vocab_size"], h)


def features(cfg: dict) -> None:
    from packet2vec.pcaps import features as pf

    pf.finalize_feature_vectors(cfg["working"], cfg["working"], cfg["labels"], cfg["options"]["threads"],
                                cfg["options"]["debug"])


def classifiers(cfg: dict) -> None:
    from packet2vec.classifiers import test as ct
    from packet2vec.classifiers import train as tr

    w = cfg["working"]
    threads = cfg["options"]["threads"]
    for name in cfg["classifiers"]:
        if name not in tr.TRAINERS:
            raise SystemExit(f"unknown classifier {name!r} (use rfc, gnb)")
        with timer(f"train {name}"):
            if name == "rfc":
                path = tr.randomForestClassifier(w, w, cfg["rfc_estimators"], n_jobs=threads,
                                                 seed=cfg["hyper"].get("seed", 42))
            else:
                path = tr.naiveBayesClassifier(w, w)
        with timer(f"test {name}"):
            ct.test_classifier(w, w, cfg["test_data"], path, cfg["labels"], cfg["hyper"]["ngram"], threads, name,
                               cfg["options"]["debug"])


def train_all(cfg: dict) -> None:
    for label, step in (("tokens", tokens), ("embeddings", embeddings), ("features", features),
                        ("classifiers", classifiers)):
        with timer(label):
            step(cfg)


def save_model(cfg: dict, dest) -> Path:
    from packet2vec.model_bundle import save_bundle

    return save_bundle(dest, cfg["working"], cfg)


def stream(cfg: dict, args) -> None:
    from packet2vec import model_bundle as mb
    from packet2vec import stream as st
    from packet2vec.sinks import make_sinks

    path = Path(args.model or cfg["model"]["path"])
    startup = (args.startup or cfg["model"]["startup"]).lower()
    if startup not in ("load", "train", "auto"):
        raise SystemExit(f"startup must be load, train or auto, not {startup!r}")
    if startup == "auto":
        try:
            mb.load_bundle(path, cfg, args.classifier, args.threshold)
            print(f"[startup] using pre-trained model {path}", flush=True)
        except mb.BundleError as e:
            print(f"[startup] {e}; training a new model", flush=True)
            startup = "train"
    if startup == "train":
        train_all(cfg)
        save_model(cfg, path)
    try:
        bundle = mb.load_bundle(path, cfg, args.classifier, args.threshold)
    except mb.BundleError as e:
        raise SystemExit(f"[startup] {e}")
    sink_names = args.sinks.split(",") if args.sinks else cfg["stream"]["sinks"]
    st.run(bundle, cfg["stream"], make_sinks(sink_names, cfg["stream"]), stdin=args.stdin, watch=args.watch,
           replay=args.replay, realtime=args.realtime, speed=args.speed,
           labels=cfg["labels"] if args.evaluate else None, idle_exit=args.idle_exit)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="python -m packet2vec", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=MODES)
    ap.add_argument("-c", "--config", help="YAML config (see packet2vec/packet2vec_config.yml)")
    ap.add_argument("--model", help="model bundle directory (default: model.path, or model.save_to for export)")
    ap.add_argument("--save-model", help="write a model bundle here after run/classifiers")
    ap.add_argument("--startup", choices=["load", "train", "auto"], help="stream: load a bundle, train, or auto")
    ap.add_argument("--classifier", help="classifier in the bundle to use (rfc, gnb)")
    ap.add_argument("--threshold", help="decision threshold: number, best_f1, or recall:<r>")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--stdin", action="store_true", help="stream: read pcap from stdin (tcpdump -w - | ...)")
    src.add_argument("--watch", help="stream: process pcap files as they appear in this folder")
    src.add_argument("--replay", help="stream: replay these pcaps (folder or glob)")
    ap.add_argument("--realtime", action="store_true", help="replay at capture speed")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed factor with --realtime")
    ap.add_argument("--evaluate", action="store_true", help="stream: label packets and report precision/recall")
    ap.add_argument("--sinks", help="comma list of console,jsonl,sqlite (default: stream.sinks)")
    ap.add_argument("--idle-exit", type=float, help="watch: stop after this many seconds without new files")
    ap.add_argument("--threads", type=int, help="override options.threads")
    ap.add_argument("--num-steps", type=int, help="override hyper.num_steps")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = cfgmod.load(args.config)
    if args.threads:
        cfg["options"]["threads"] = args.threads
    if args.num_steps:
        cfg["hyper"]["num_steps"] = args.num_steps
    save_to = args.save_model or cfg["model"].get("save_to")

    with timer(args.mode):
        if args.mode == "run":
            train_all(cfg)
            if save_to:
                save_model(cfg, save_to)
        elif args.mode == "tokens":
            tokens(cfg)
        elif args.mode == "embeddings":
            embeddings(cfg)
        elif args.mode == "features":
            features(cfg)
        elif args.mode == "classifiers":
            classifiers(cfg)
            if save_to:
                save_model(cfg, save_to)
        elif args.mode == "export":
            save_model(cfg, args.model or save_to or cfg["model"]["path"])
        elif args.mode == "stream":
            if not (args.stdin or args.watch or args.replay):
                raise SystemExit("stream needs one of --stdin, --watch DIR, --replay PATTERN")
            stream(cfg, args)


if __name__ == "__main__":
    main(sys.argv[1:])
