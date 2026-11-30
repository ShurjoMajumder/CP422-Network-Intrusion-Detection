"""packet2vec command line (port of the original main.py, plus `export` and `stream`).

  python -m packet2vec run          -c CONFIG [--save-model DIR]   tokens -> embeddings -> features -> classifiers
  python -m packet2vec tokens       -c CONFIG                      Alg. 1-2: dictionary + token ids (Java) -> Parquet
  python -m packet2vec embeddings   -c CONFIG                      Alg. 3: Spark MLlib Word2Vec
  python -m packet2vec features     -c CONFIG                      Alg. 4: mean embedding per packet (Spark)
  python -m packet2vec classifiers  -c CONFIG [--save-model DIR]   Alg. 5: MLlib classifiers + test report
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


PHASES = ["tokens", "embeddings", "features", "classifiers"]

# Small local artefacts that later phases and the bundle need; also kept under spark_dir so a run can resume
# with start_at on fresh compute (where the local working dir is gone).
PERSISTED = {"tokens": ["dict/dictionary.bin"],
             "embeddings": ["embeddings_model/embeddings.npy", "embeddings_model/embeddings_meta.json"]}
OPTIONAL = {"embeddings_model/embeddings_meta.json"}  # informational only; resuming works without it


def _artifact(cfg: dict, rel: str) -> str:
    """Where a persisted file lives under spark_dir (a Spark blob; see spark_io.py)."""
    return cfgmod.spark_path(cfg, "artifacts", rel.replace("/", "__").replace(".", "_"))


def _persist(cfg: dict, phase: str) -> None:
    from packet2vec.spark_io import write_blob

    for rel in PERSISTED.get(phase, []):
        src = Path(cfg["working"]) / rel
        if src.exists():
            write_blob(_artifact(cfg, rel), src.read_bytes())


def _restore(cfg: dict, before: str) -> None:
    """Copies back the persisted outputs of the phases before `before` when they are missing locally."""
    from packet2vec.spark_io import read_blob

    for phase in PHASES[:PHASES.index(before)]:
        for rel in PERSISTED.get(phase, []):
            local = Path(cfg["working"]) / rel
            if local.exists():
                continue
            try:
                data = read_blob(_artifact(cfg, rel))
            except Exception:
                if rel in OPTIONAL:
                    continue
                raise SystemExit(f"cannot start at {before}: {local} is missing and no saved copy was found under "
                                 f"{cfgmod.spark_path(cfg, 'artifacts')}. Run from an earlier phase first.")
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(data)
            print(f"[resume] restored {rel} from {_artifact(cfg, rel)}", flush=True)


def tokens(cfg: dict) -> None:
    from packet2vec.pcaps import process

    process.main(cfg)
    _persist(cfg, "tokens")


def embeddings(cfg: dict) -> None:
    from packet2vec.embeddings import train as te

    te.create(cfg)
    _persist(cfg, "embeddings")


def features(cfg: dict) -> None:
    from packet2vec.pcaps import features as pf

    pf.finalize_feature_vectors(cfg)


def classifiers(cfg: dict) -> list[str]:
    """Trains and tests each configured classifier. A classifier that fails is reported and skipped, so the
    others still get tested and saved; fails only if none succeeds. Returns the names that succeeded."""
    import traceback

    from packet2vec.classifiers import test as ct
    from packet2vec.classifiers import train as tr

    unknown = [n for n in cfg["classifiers"] if n not in tr.NAMES]
    if unknown:
        raise SystemExit(f"unknown classifier(s) {unknown} (use {', '.join(tr.NAMES)})")
    done, failed, models = [], {}, {}
    for name in cfg["classifiers"]:
        try:
            with timer(f"train {name}"):
                model = tr.train(cfg, name)
            with timer(f"test {name}"):
                ct.test_classifier(cfg, model, name)
            done.append(name)
            models[name] = model
        except Exception as e:
            traceback.print_exc()
            failed[name] = f"{type(e).__name__}: {e}"
            print(f"[classifiers] {name} FAILED, continuing with the others: {failed[name][:300]}", flush=True)
    if not done:
        raise RuntimeError(f"every classifier failed: {failed}")
    cfg["_trained_classifiers"] = done
    cfg["_trained_models"] = models
    if failed:
        print(f"[classifiers] trained {done}; failed {list(failed)}", flush=True)
    return done


def train_all(cfg: dict, start_at: str = "tokens") -> None:
    if start_at not in PHASES:
        raise SystemExit(f"start_at must be one of {', '.join(PHASES)}, not {start_at!r}")
    if start_at != "tokens":
        print(f"[resume] starting at {start_at}; reusing earlier phases' outputs under {cfg['spark_dir']}", flush=True)
        _restore(cfg, start_at)
    steps = {"tokens": tokens, "embeddings": embeddings, "features": features, "classifiers": classifiers}
    for label in PHASES[PHASES.index(start_at):]:
        with timer(label):
            steps[label](cfg)


def save_model(cfg: dict, dest) -> Path:
    from packet2vec.model_bundle import save_bundle

    return save_bundle(dest, cfg["working"], cfg, cfg.get("_trained_classifiers"), cfg.get("_trained_models"))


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
            mb.load_bundle(path, cfg, args.classifier, args.threshold, load_model=False)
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
    ap.add_argument("--start-at", choices=["tokens", "embeddings", "features", "classifiers"], default="tokens",
                    help="run: skip the earlier phases and reuse their outputs")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = cfgmod.load(args.config)
    if args.threads:
        cfg["options"]["threads"] = args.threads
    save_to = args.save_model or cfg["model"].get("save_to")

    with timer(args.mode):
        if args.mode == "run":
            train_all(cfg, args.start_at)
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
            _restore(cfg, "classifiers")
            save_model(cfg, args.model or save_to or cfg["model"]["path"])
        elif args.mode == "stream":
            if not (args.stdin or args.watch or args.replay):
                raise SystemExit("stream needs one of --stdin, --watch DIR, --replay PATTERN")
            stream(cfg, args)


if __name__ == "__main__":
    main(sys.argv[1:])
