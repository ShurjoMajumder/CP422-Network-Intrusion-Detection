"""Pre-trained model bundles: one folder with everything inference needs, so `stream` can start without training.

Everything in a bundle is written and read through Spark, because Python's /Volumes mount on Databricks serverless
is unreliable (see spark_io.py). Small files are blobs (one-row Parquet tables):

models/<name>/
  manifest/               blob: JSON settings, thresholds, versions, training files (written last)
  dictionary/             blob: n-gram dictionary (Java format; unpacked to local disk for the Java featurizer)
  embeddings/             blob: .npy [vocab_size, embedding_size] float32 Word2Vec vectors by dictionary id
  metrics_<clf>/          blob: test report per classifier
  word2vec/               Spark Word2VecModel
  classifiers/<clf>/      classification model per classifier (MLlib, or packet2vec's Gaussian NB)

Loading needs a SparkSession. On Databricks serverless the bundle must be on a /Volumes path.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import platform
import struct
import subprocess
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from packet2vec import parallelpcap as pp

FORMAT_VERSION = 3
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
    local_dir: Path
    metrics: dict = field(default_factory=dict)

    @property
    def dict_path(self) -> Path:
        """Local copy of the dictionary (the Java featurizer reads a file)."""
        return self.local_dir / "dictionary.bin"

    @property
    def ngram(self) -> list[int]:
        return list(self.manifest["ngram"])

    @property
    def name(self) -> str:
        return self.path.name


def _sub(path, *parts) -> str:
    return "/".join([str(path).replace("\\", "/").rstrip("/"), *parts])


def parse_dictionary_header(data: bytes, where: str = "dictionary") -> tuple[list[int], int]:
    """(ngram sizes, vocab_size) from the bytes of a dictionary written by the Java CountDictionary."""
    if len(data) < 12 or data[:4] != b"P2VD":
        raise BundleError(f"{where} is not a packet2vec dictionary")
    version, n = struct.unpack_from("<ii", data, 4)
    if version != 1:
        raise BundleError(f"{where}: unsupported dictionary version {version}")
    sizes = list(struct.unpack_from(f"<{n}i", data, 12))
    (vocab,) = struct.unpack_from("<i", data, 12 + 4 * n)
    return sizes, vocab


def read_dictionary_header(path) -> tuple[list[int], int]:
    with open(path, "rb") as f:
        return parse_dictionary_header(f.read(4096), str(path))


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


def _training_pcaps(train_dir: Path) -> list[dict]:
    """Names (and sizes, where readable) of the training pcaps, for the manifest. These are usually symlinks to a
    volume, and following one can fail on Databricks ([Errno 126]), so a failure only drops the size."""
    out = []
    try:
        entries = sorted(train_dir.iterdir())
    except OSError:
        return out
    for p in entries:
        try:
            size = p.stat().st_size
        except OSError:
            size = None
        out.append({"name": p.name, "bytes": size})
    return out


def bundle_exists(path) -> bool:
    from packet2vec.spark_io import blob_exists

    return blob_exists(_sub(path, "manifest"))


def _save_model(model, path: str) -> None:
    if hasattr(model, "predict_proba_numpy"):  # packet2vec's Gaussian NB
        model.save(path)
    else:
        model.write().overwrite().save(path)


def save_bundle(dest, working, cfg: dict, classifiers: list[str] | None = None, models: dict | None = None) -> Path:
    """Writes a bundle at `dest` from the local Java/numpy outputs and the trained models.

    `models` maps classifier name -> fitted model (from the classifiers phase); names without one are loaded from
    spark_dir. The manifest is written last, so a bundle without one is incomplete.
    """
    from packet2vec.classifiers.train import load_model, model_path
    from packet2vec.embeddings.train import load as load_w2v
    from packet2vec.spark_io import write_blob, write_json

    working = Path(working)
    dest = Path(dest)
    models = models or {}
    dict_file = working / "dict" / "dictionary.bin"
    emb_file = working / "embeddings_model" / "embeddings.npy"
    for f in (dict_file, emb_file):
        if not f.exists():
            raise BundleError(f"{f} not found; run the full pipeline (or `run`) before saving a bundle")
    names = list(classifiers or cfg["classifiers"])
    clf_info, metrics_by_name = {}, {}
    for c in names:
        m = working / f"{c}_metrics.json"
        if not m.exists():
            raise BundleError(f"{m} is missing; run the classifiers phase so the model type and threshold are known")
        metrics = json.loads(m.read_text())
        metrics_by_name[c] = metrics
        o = metrics.get("overall_at_0.5", {})
        clf_info[c] = {"path": f"classifiers/{c}", "type": metrics.get("model_type"),
                       "best_f1_threshold": metrics.get("best_f1_threshold"), "best_f1": metrics.get("best_f1"),
                       "roc_auc": o.get("roc_auc"), "pr_auc": o.get("pr_auc")}
    if not names:
        raise BundleError("no trained classifiers to save")

    dict_bytes = dict_file.read_bytes()
    ngram, vocab = parse_dictionary_header(dict_bytes, str(dict_file))
    emb = np.load(emb_file, mmap_mode="r")
    if emb.shape[0] != vocab:
        raise BundleError(f"embeddings have {emb.shape[0]} rows but the dictionary vocab_size is {vocab}")

    write_blob(_sub(dest, "dictionary"), dict_bytes)
    write_blob(_sub(dest, "embeddings"), emb_file.read_bytes())
    for c in names:
        write_json(_sub(dest, f"metrics_{c}"), metrics_by_name[c])
    load_w2v(cfg).write().overwrite().save(_sub(dest, "word2vec"))
    for c in names:
        model = models.get(c) or load_model(model_path(cfg, c), clf_info[c]["type"])
        _save_model(model, _sub(dest, "classifiers", c))

    emb_meta_file = working / "embeddings_model" / "embeddings_meta.json"
    emb_meta = json.loads(emb_meta_file.read_text()) if emb_meta_file.exists() else {}
    train_files = _training_pcaps(Path(cfg["train_data"]))
    default = cfg["model"].get("classifier") if cfg["model"].get("classifier") in names else names[0]
    write_json(_sub(dest, "manifest"), {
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
    })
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
                        "(retrain, or re-save it with `mode: export`)")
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
    """Validates and loads a bundle (needs Spark). With load_model=False the classifier itself is not loaded."""
    from packet2vec.spark_io import read_blob, read_json

    path = Path(path)
    try:
        manifest = read_json(_sub(path, "manifest"))
    except Exception as e:
        raise BundleError(f"no model bundle at {path} (cannot read its manifest: {type(e).__name__})") from e
    problems = check_compatible(manifest, cfg)
    if problems:
        raise BundleError(f"bundle {path} does not match the configuration: " + "; ".join(problems))

    dict_bytes = read_blob(_sub(path, "dictionary"))
    ngram, vocab = parse_dictionary_header(dict_bytes, f"{path}/dictionary")
    if ngram != manifest["ngram"] or vocab != manifest["vocab_size"]:
        raise BundleError(f"{path}/dictionary does not match the manifest")
    local_dir = Path(tempfile.mkdtemp(prefix=f"p2v_bundle_{path.name}_"))
    (local_dir / "dictionary.bin").write_bytes(dict_bytes)
    emb = np.load(io.BytesIO(read_blob(_sub(path, "embeddings")))).astype(np.float32)
    if emb.shape != (manifest["vocab_size"], manifest["embedding_size"]):
        raise BundleError(f"{path}/embeddings has shape {emb.shape}, expected "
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
        clf = load_spark_model(_sub(path, info["path"]), info["type"])
    try:
        metrics = read_json(_sub(path, f"metrics_{name}"))
    except Exception:
        metrics = {}
    if threshold is None:
        threshold = (cfg or {}).get("model", {}).get("threshold", "best_f1")
    thr = choose_threshold(metrics, threshold)
    return Bundle(path, manifest, emb, clf, name, thr, local_dir, metrics)
