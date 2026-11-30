"""Pre-trained model bundles: one folder with everything inference needs, so `stream` can start without training.

models/<name>/
  manifest.json           settings, thresholds, versions, training files
  dictionary.bin          n-gram dictionary (Java format)
  embeddings.npy          [vocab_size, embedding_size] float32 Word2Vec vectors by dictionary id (Java featurizer)
  word2vec/               Spark Word2VecModel
  classifiers/<clf>/      Spark classification model per classifier (rfc, gnb, lr, mlp)
  <clf>_metrics.json      test report per classifier (if the test phase ran)

Loading needs a SparkSession for the classifier. On Databricks serverless the bundle must be on a /Volumes path so
Spark can read it.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import shutil
import struct
import subprocess
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from packet2vec import parallelpcap as pp

FORMAT_VERSION = 2
# NgramOperator.OFFSET in the Java library: n-grams start 38 bytes into an Ethernet frame, i.e. 24 bytes after the
# link-layer header for any supported link type (40 for Linux cooked captures such as UNSW-NB15's).
NGRAM_OFFSET = 38


class BundleError(Exception):
    """The bundle is missing, damaged, or does not match the configuration."""


@dataclass
class Bundle:
    path: Path
    manifest: dict
    embeddings: np.ndarray
    classifier: object
    classifier_name: str
    threshold: float
    metrics: dict = field(default_factory=dict)

    @property
    def dict_path(self) -> Path:
        return self.path / "dictionary.bin"

    @property
    def ngram(self) -> list[int]:
        return list(self.manifest["ngram"])

    @property
    def name(self) -> str:
        return self.path.name


def read_dictionary_header(path) -> tuple[list[int], int]:
    """(ngram sizes, vocab_size) from a dictionary.bin written by the Java CountDictionary."""
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] != b"P2VD":
            raise BundleError(f"{path} is not a packet2vec dictionary")
        version, n = struct.unpack("<ii", head[4:12])
        if version != 1:
            raise BundleError(f"{path}: unsupported dictionary version {version}")
        sizes = list(struct.unpack(f"<{n}i", f.read(4 * n)))
        (vocab,) = struct.unpack("<i", f.read(4))
    return sizes, vocab


def _git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).parent).stdout.strip() or None
    except Exception:
        return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _versions() -> dict:
    import pyspark

    v = {"python": platform.python_version(), "numpy": np.__version__, "pyspark": pyspark.__version__}
    jar = pp.jar_path()
    if jar.exists():
        v["parallelpcap_jar_sha256"] = _sha256(jar)
    return v


def bundle_exists(path) -> bool:
    return (Path(path) / "manifest.json").is_file()


def _copy_dir(src: Path, dest: Path) -> None:
    from packet2vec.common import copy_tree

    if not src.is_dir():
        raise BundleError(f"{src} not found; run the full pipeline (or `run`) before saving a bundle")
    copy_tree(src, dest)


def save_bundle(dest, working, cfg: dict, classifiers: list[str] | None = None) -> Path:
    """Copies the trained artefacts (Java dictionary, Spark models) into a new bundle at `dest`, replacing any."""
    from packet2vec.classifiers.train import model_path
    from packet2vec.embeddings.train import model_path as w2v_path

    working = Path(working)
    dest = Path(dest)
    dict_file = working / "dict" / "dictionary.bin"
    emb_file = working / "embeddings_model" / "embeddings.npy"
    for f in (dict_file, emb_file):
        if not f.exists():
            raise BundleError(f"{f} not found; run the full pipeline (or `run`) before saving a bundle")
    names = [c for c in (classifiers or cfg["classifiers"]) if Path(model_path(cfg, c)).is_dir()]
    if not names:
        raise BundleError(f"no trained classifiers under {model_path(cfg, '')}")

    ngram, vocab = read_dictionary_header(dict_file)
    emb = np.load(emb_file, mmap_mode="r")
    if emb.shape[0] != vocab:
        raise BundleError(f"embeddings have {emb.shape[0]} rows but the dictionary vocab_size is {vocab}")

    tmp = dest.with_name(dest.name + ".tmp")
    from packet2vec.common import remove_path

    remove_path(tmp)
    tmp.mkdir(parents=True)
    shutil.copyfile(dict_file, tmp / "dictionary.bin")
    shutil.copyfile(emb_file, tmp / "embeddings.npy")
    _copy_dir(Path(w2v_path(cfg)), tmp / "word2vec")
    clf_info = {}
    for c in names:
        _copy_dir(Path(model_path(cfg, c)), tmp / "classifiers" / c)
        info = {"path": f"classifiers/{c}"}
        m = working / f"{c}_metrics.json"
        if m.exists():
            shutil.copyfile(m, tmp / f"{c}_metrics.json")
            metrics = json.loads(m.read_text())
            o = metrics.get("overall_at_0.5", {})
            info.update(type=metrics.get("model_type"), best_f1_threshold=metrics.get("best_f1_threshold"),
                        best_f1=metrics.get("best_f1"), roc_auc=o.get("roc_auc"), pr_auc=o.get("pr_auc"))
        if not info.get("type"):
            raise BundleError(f"{m} is missing; run the classifiers phase so the model type and threshold are known")
        clf_info[c] = info

    emb_meta_file = working / "embeddings_model" / "embeddings_meta.json"
    emb_meta = json.loads(emb_meta_file.read_text()) if emb_meta_file.exists() else {}
    train_dir = Path(cfg["train_data"])
    train_files = []
    if train_dir.is_dir():
        train_files = [{"name": p.name, "bytes": p.stat().st_size} for p in sorted(train_dir.iterdir()) if p.is_file()]
    default = cfg["model"].get("classifier") if cfg["model"].get("classifier") in names else names[0]
    manifest = {
        "format_version": FORMAT_VERSION,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "versions": _versions(),
        "ngram": ngram,
        "ngram_offset": NGRAM_OFFSET,
        "vocab_size": vocab,
        "embedding_size": int(emb.shape[1]),
        "word2vec": {k: v for k, v in emb_meta.items() if k != "vocab_size"},
        "labels": {"kind": cfg["labels"].get("kind")},
        "classifiers": clf_info,
        "default_classifier": default,
        "training_pcaps": train_files,
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2))
    remove_path(dest)
    try:
        tmp.rename(dest)
    except OSError:  # some mounts (e.g. Databricks /Volumes) may not rename directories
        _copy_dir(tmp, dest)
        try:
            remove_path(tmp)
        except OSError as e:
            print(f"[bundle] could not remove {tmp}: {e}", flush=True)
    print(f"[bundle] saved {dest} ({', '.join(names)}; default {default})", flush=True)
    return dest


def choose_threshold(metrics: dict, spec) -> float:
    """`spec` is a number, "best_f1", or "recall:<r>" (highest threshold that still reaches recall r)."""
    if spec is None or spec == "":
        spec = "best_f1"
    if isinstance(spec, (int, float)):
        return float(spec)
    s = str(spec).strip().lower()
    try:
        return float(s)
    except ValueError:
        pass
    if s == "best_f1":
        t = metrics.get("best_f1_threshold")
        return float(t) if t is not None else 0.5
    if s.startswith("recall:"):
        target = float(s.split(":", 1)[1])
        ok = [p["threshold"] for p in metrics.get("pr_table", []) if p["recall"] >= target]
        if not ok:
            raise BundleError(f"no threshold reaches recall {target}; use best_f1 or a number")
        return float(max(ok))
    raise BundleError(f"unknown threshold setting {spec!r} (use best_f1, recall:<r>, or a number)")


def check_compatible(manifest: dict, cfg: dict | None) -> list[str]:
    """Reasons the bundle does not match the config (empty if it does)."""
    problems = []
    if manifest.get("format_version") != FORMAT_VERSION:
        problems.append(f"bundle format {manifest.get('format_version')} != supported {FORMAT_VERSION} "
                        "(bundles from the TensorFlow/scikit-learn version must be retrained)")
    if manifest.get("ngram_offset") != NGRAM_OFFSET:
        problems.append(f"bundle n-gram offset {manifest.get('ngram_offset')} != {NGRAM_OFFSET}")
    if cfg is not None:
        h = cfg["hyper"]
        if list(manifest.get("ngram", [])) != list(h["ngram"]):
            problems.append(f"bundle ngram {manifest.get('ngram')} != config ngram {h['ngram']}")
        if manifest.get("vocab_size") != h["vocab_size"]:
            problems.append(f"bundle vocab_size {manifest.get('vocab_size')} != config vocab_size {h['vocab_size']}")
    return problems


def load_bundle(path, cfg: dict | None = None, classifier: str | None = None, threshold=None,
                load_model: bool = True) -> Bundle:
    """Validates and loads a bundle. With load_model=False the Spark classifier is not loaded (no Spark needed)."""
    path = Path(path)
    if not bundle_exists(path):
        raise BundleError(f"no model bundle at {path} (missing manifest.json)")
    manifest = json.loads((path / "manifest.json").read_text())
    problems = check_compatible(manifest, cfg)
    if problems:
        raise BundleError(f"bundle {path} does not match the configuration: " + "; ".join(problems))

    ngram, vocab = read_dictionary_header(path / "dictionary.bin")
    if ngram != manifest["ngram"] or vocab != manifest["vocab_size"]:
        raise BundleError(f"{path}/dictionary.bin does not match manifest.json")
    emb = np.load(path / "embeddings.npy").astype(np.float32)
    if emb.shape != (manifest["vocab_size"], manifest["embedding_size"]):
        raise BundleError(f"{path}/embeddings.npy has shape {emb.shape}, expected "
                          f"({manifest['vocab_size']}, {manifest['embedding_size']})")

    name = classifier or (cfg or {}).get("model", {}).get("classifier") or manifest["default_classifier"]
    if name not in manifest["classifiers"]:
        raise BundleError(f"classifier {name!r} is not in bundle {path} (has {list(manifest['classifiers'])})")
    info = manifest["classifiers"][name]
    clf = None
    if load_model:
        import pyspark

        from packet2vec.classifiers.train import load_model as load_spark_model

        built = manifest.get("versions", {}).get("pyspark", "")
        if built.split(".")[:1] != pyspark.__version__.split(".")[:1]:
            warnings.warn(f"bundle was saved with pyspark {built}, running {pyspark.__version__}")
        clf = load_spark_model(str(path / info["path"]).replace("\\", "/"), info["type"])
    metrics_file = path / f"{name}_metrics.json"
    metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
    if threshold is None:
        threshold = (cfg or {}).get("model", {}).get("threshold", "best_f1")
    thr = choose_threshold(metrics, threshold)
    return Bundle(path, manifest, emb, clf, name, thr, metrics)
