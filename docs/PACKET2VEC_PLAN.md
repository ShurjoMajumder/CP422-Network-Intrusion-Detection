# Packet2Vec Port: Implementation Plan (Java + Python)

**Goal:** do what `sandialabs/packet2vec` does, in Java + Python instead of C++ + Python. The C++/Boost `ParallelPcap` module becomes a Java library. Boost.Python becomes **JPype**, which loads the JVM inside the Python process, the same way Boost.Python loaded C++. The Python side (TensorFlow word2vec, scikit-learn classifiers, plots) is kept and updated to Python 3.12.

Sources: Goodman, Zimmerman and Hudson, *Packet2Vec* (arXiv:2004.14477), and the `sandialabs/packet2vec` repository.

**Update (2026-11-29): the embeddings and classifier phases now use Spark MLlib instead of TensorFlow and scikit-learn** (Word2Vec with hierarchical softmax instead of NCE; RandomForest, Gaussian NaiveBayes, LogisticRegression, MLP; bundle format 2 holds the Spark models). Tables in §1, §5 and §6 below that mention TensorFlow, h5 files or `num_steps` describe the first version. The Java tokenizer also reads Linux cooked captures (the UNSW pcaps' link type), with n-grams starting 24 bytes after the link-layer header.

**Status (2026-11-29):** M1–M7 are implemented (`java/parallelpcap`, `packet2vec/`) and checked end to end on synthetic pcaps (`python -m packet2vec.synthetic`). Not done yet: M0's check of the real UNSW pcaps, M2's thread-scaling measurement on real data, and M8 (the full UNSW run). Two departures from the text below: the command line uses `argparse` rather than `docopt-ng`, and the bundle records training pcap names and sizes rather than SHA-256 hashes, since hashing ~100 GB would be slow.

## 1. What packet2vec does (and what we keep)

The pipeline and the command line stay as they are, with two additions (`export` and `stream`, see §6–§7):

```
python -m packet2vec.main run|tokens|embeddings|features|classifiers -c packet2vec_config.yml
python -m packet2vec.main export -c packet2vec_config.yml --model models/<name>     # new
python -m packet2vec.main stream -c packet2vec_config.yml [--model models/<name>]   # new
```

| Phase (paper) | Mode | What happens | Implemented in |
|---|---|---|---|
| 1. Dictionary (Alg. 1) | `tokens` | Read every training pcap, n-gram every packet from byte 38 onward (IPs/ports skipped), count n-grams, keep the top `vocab_size` as integer ids | **Java** (was C++) |
| 2. Translate (Alg. 2) | `tokens` | Re-read each pcap and write the packets as integer ids, both as one flat list per file (`intVector`) and as one list per packet (`intVectorVector`) | **Java** |
| 3. Embeddings (Alg. 3) | `embeddings` | Skip-gram word2vec with NCE loss, trained file by file; each file continues from the previous model | Python / TensorFlow (kept) |
| 4. Features (Alg. 4) | `features` | For each packet, the mean of its n-gram embeddings → `X`; label each packet from the ground truth → `y`; save to `.h5` | **Java** (math, labels) + Python (h5) |
| 5. Classifier (Alg. 5) | `classifiers` | RandomForest with `warm_start` (+10 trees per file that has attacks), GaussianNB with `partial_fit` | Python / scikit-learn (kept) |
| Testing (§3.1) | `classifiers` | For each test pcap: n-gram → translate → average → `predict_proba`. Report ROC-AUC, PR-AUC, F1, confusion matrix; ROC/PR plots | **Java** (`TestPcap`) + Python |

Hyperparameters stay as in the paper and repo: `ngram=2`, `vocab_size=50000`, `embedding_size=128`, `batch_size=128`, `skip_window=1`, `num_skips=2`, `num_negative=64`, `num_steps=100001`, SGD learning rate 1.0, RFC 10 estimators per file, `threads=10`.

**Dataset:** the original labels DARPA-2009. This project uses **UNSW-NB15** (the pcaps are already in the Volume). The labeler is the only part that depends on the dataset, so it sits behind an interface with two implementations: `UnswNb15Labeler` (used) and a direct port of `DARPA2009` (kept for completeness).

## 2. Repository layout

```
CP422-Network-Intrusion-Detection/
  packet2vec/                       # Python package (port of the original repo's Python code)
    main.py                         # same modes and config file as the original
    packet2vec_config.yml
    common.py                       # timer, natural_keys (fixed missing `import re`), check_path
    parallelpcap.py                 # JPype shim: same function/class names as the Boost module
    pcaps/process.py                # tokens phase  → parallelpcap.ReadPcap(...)
    pcaps/features.py               # features phase → Packet2Vec.generateX/generateY → .h5
    embeddings/word2vec.py          # TF word2vec (tf.compat.v1 graph, as original)
    embeddings/helpers.py           # generate_batch, is_batch_good (unchanged)
    embeddings/train.py             # create / update loop over intVector files (unchanged)
    classifiers/train.py            # RFC warm_start, GaussianNB partial_fit (unchanged logic)
    classifiers/test.py             # TestPcap-based evaluation + report (ngram from config)
    plot/plot.py                    # ROC / PR png (unchanged)
    model_bundle.py                 # new: save / load / validate a pre-trained model bundle (§6)
    stream.py                       # new: streaming mode (§7)
    sinks.py                        # new: console / JSONL / SQLite alert outputs
  models/                           # saved bundles (git-ignored; share them via the Volume or a release)
  java/parallelpcap/
    pom.xml                         # Maven, Java 17, JUnit 5; no runtime dependencies
    src/main/java/ca/cp422/parallelpcap/
      ...                           # see §3
    src/test/java/...
```

Python dependencies to add: `jpype1`, `tensorflow` (2.16+ supports Python 3.12; CPU is fine), `scikit-learn`, `h5py`, `joblib`, `pyyaml`, `docopt-ng`. `numpy`, `matplotlib` and `scapy` are already in `pyproject.toml`. The only new system requirement is a **JDK 17+** and Maven. Boost and CMake are no longer needed.

## 3. Java port of ParallelPcap

### Class mapping (one-to-one with the C++ headers)

| C++ (`ParallelPcap/*.hpp`) | Java class | Notes |
|---|---|---|
| `Pcap.hpp` (`Pcap`) | `Pcap` | Reads a classic pcap with `FileChannel` + `ByteBuffer` (handles both byte orders via `ByteOrder`, and the nanosecond magic too). Records are read **sequentially from byte 24**; the C++ "guess the first record" heuristic isn't needed |
| `Pcap.hpp` (`NgramOperator`) | `NgramOperator` | `for i in [38, len − n]` → one n-gram per position; multiple n sizes concatenated per packet, as the C++ does |
| `Packet.hpp` | `PacketHeader`, `Packet` | `ts_sec, ts_usec, incl_len, orig_len`, `byte[] data` |
| `PacketInfo.hpp` | `PacketInfo` | Ethernet → IPv4 → TCP/UDP fields: src/dst IP, ports, protocol (same fixed offsets as the C++: 14 / 34) |
| `CountDictionary.hpp` | `CountDictionary` | `ConcurrentHashMap<Key, LongAdder>` replaces the mutex-guarded hash buckets; `finalize()` sorts by count and assigns ids 1..V; `getWord2Int()` returns 0 (UNK) for anything else |
| `ReadPcap.hpp` | `ReadPcap` | Two passes, exactly like the C++: pass 1 counts n-grams (and saves per-packet header info for labels), then `finalize()`; pass 2 translates and writes `intVector` / `intVectorVector` |
| `Packet2Vec.hpp` | `Packet2Vec` | `generateX(tokenFile)` → `float[N*D]` (means); `generateY(pcapInfoFile)` → `int[N]` |
| `TestPcap.hpp` | `TestPcap` | `featureVector(pcapPath)` / `labelVector()` for the test phase |
| `DARPA2009.hpp` | `Labeler` interface + `Darpa2009Labeler`, `UnswNb15Labeler` | see §4 |
| *(new)* | `PcapStreamReader` | Incremental pcap reader over an `InputStream` (stdin, or a file that is still being written): reads the 24-byte global header once, then blocks for each 16-byte record header + body (§7) |
| *(new)* | `StreamFeaturizer` | Holds the dictionary and embedding matrix; `nextBatch(maxPackets, maxMillis)` returns one micro-batch of features `float[N*D]` plus the per-packet info (ts, 5-tuple, length) |
| `Util.hpp` | `Parallel` | `setParallelPcapThreads(n)` → a shared `ForkJoinPool(n)`; work is split over packets with parallel streams inside that pool, which matches the C++ `std::thread` index ranges |
| `ByteManipulations.hpp` | not needed | `ByteBuffer.order(...)` does it |
| `ParallelPcapExt.cpp` (Boost.Python) | `packet2vec/parallelpcap.py` (JPype) | see below |

N-gram keys: for n ≤ 4 the bytes are packed into an `int`, so `CountDictionary` keys are plain integers and there is no `String` allocation per n-gram. This also avoids the C++ bug where n-grams containing a `0x00` byte were cut short (see §5).

### Parallelism

The same places as the C++ are parallel: n-gramming packets, counting, `finalize()`, translating, plus `generateX`, which the C++ left serial because of the Python GIL; the JVM doesn't have that problem. Pcap file reading stays serial per file, as in the paper.

### Python bridge (replaces Boost.Python)

`packet2vec/parallelpcap.py` starts the JVM once with the jar on the classpath and re-exports the same names the original Python code imported, so `process.py`, `features.py` and `test.py` change very little:

```python
import jpype, jpype.imports, numpy as np
jpype.startJVM(classpath=[JAR_PATH])        # JAR_PATH from config / env PARALLELPCAP_JAR
from ca.cp422.parallelpcap import ReadPcap as _ReadPcap, Packet2Vec as _P2V, TestPcap as _TP, Parallel

def setParallelPcapThreads(n): Parallel.setThreads(n)
def ReadPcap(input_dir, ngrams, vocab_size, output_dir, debug=False):
    _ReadPcap(input_dir, jpype.JArray(jpype.JInt)(ngrams), vocab_size, output_dir, debug).run()

class Packet2Vec:
    def __init__(self, embeddings, labels_path, debug=False):
        e = np.ascontiguousarray(embeddings, dtype=np.float32)
        self._j = _P2V(jpype.JArray(jpype.JFloat)(e.ravel()), e.shape[0], e.shape[1], labels_path, debug)
    def generateX(self, token_path):
        x = np.asarray(self._j.generateX(token_path))    # primitive arrays convert via the buffer protocol
        return x.reshape(-1, self._j.dim())
    def generateY(self, info_path): return np.asarray(self._j.generateY(info_path), dtype=np.int32)
# TestPcap wrapped the same way: featureVector(path) -> [N, D] float32, labelVector() -> [N]
```

Large arrays cross as primitive `float[]` / `int[]`, which JPype exposes to numpy directly without per-element copying.

### Files written (same folder structure as the original)

Boost text archives are replaced with simple little-endian binary files:

| Path under `working/` | Original | Port |
|---|---|---|
| `dict/dictionary.bin` | Boost text archive of the whole dictionary | `int32 n, vocab_size` + `n × (int32 key, int64 count, int32 id)` |
| `intVector/intVector_<stem>.bin` | flat native `size_t` | **unchanged**: flat little-endian `int64`, so `embeddings/train.py` reads it as before |
| `intVectorVector/intVectorVector_<stem>.bin` | Boost text archive of `vector<vector<size_t>>` | `int32 numPackets`, then per packet `int32 len` + `len × int32 id` |
| `pcaps/<stem>.bin` | Boost text archive of the **entire pcap** (bigger than the input) | per-packet header info only: `ts_sec, ts_usec, srcIP, dstIP, sport, dport, proto` (all labels need) |
| `embeddings_model/` | TF1 checkpoint | TF checkpoint (same) |
| `features/<stem>_features.h5` | `vectors` float32 [N,128], `labels` int32 [N] | same |
| `classifiers/{rfc,gnb}.joblib`, reports, `plots/*.png` | | same (plus `y_true`/`y_score` saved per classifier) |

## 4. Labels for UNSW-NB15

`DARPA2009.hpp` matched each packet against ground-truth rows on source IP, destination IP and time window. `UnswNb15Labeler` does the same against the UNSW-NB15 ground truth (`UNSW-NB15_GT.csv`, or the four flow CSVs with `label`/`attack_cat`). It indexes rows by source IP, and labels a packet 1 when src IP, dst IP, ports and protocol match and `start ≤ ts ≤ stop`. Both directions are tried, because UNSW flows are bidirectional. UNSW times are already epoch seconds, so the DARPA +5 h time-zone shift is not applied. `attacks()` returns `attack_cat` per packet, as the C++ returned event types.

## 5. Original quirks: what we keep and what we fix

| Quirk in the C++/Python | Decision |
|---|---|
| Fixed offset 38 (assumes Ethernet + IPv4 without options + TCP/UDP) | **Keep**: it is the paper's method. A `--strip` option may be added later as an experiment |
| N-grams with a `0x00` byte are truncated (C-string bug) | **Fix** (integer keys); this is a bug, not the method |
| Vocab off-by-one (only `V−1` real ids used) | **Fix**: ids 1..V−1 real + 0 = UNK, so the table still has `V` rows and stays compatible with word2vec's `vocab_size` |
| Packet with no n-grams → NaN feature vector | **Fix**: zero vector |
| Empty or very small pcap → crash or division by zero | **Fix**: handle gracefully |
| Test phase hard-codes `ngram=[2]` | **Fix**: read from config |
| `y_true`/`y_score` overwritten by the second classifier | **Fix**: one file per classifier |
| Word2vec pinned to `/gpu:0` | **Fix**: soft device placement, so it runs on CPU |
| Word2vec runs the full 100k steps for *every* file | **Keep** (that is Alg. 3), but expose `num_steps` in the config for faster runs on a subset |

## 6. Pre-trained models: save, load, or train at startup

The original only keeps its outputs scattered across `working/` (a dictionary archive, a TF checkpoint, a joblib file). Classifying anything requires that whole folder plus TensorFlow. The port adds a **model bundle**: one folder that holds everything inference needs, so a trained model can be copied to another machine and used straight away, including for streaming.

### Bundle layout

```
models/<name>/
  manifest.json        # format_version, created_at, git sha, package versions (sklearn, numpy, jar)
                       # ngram, offset (38), vocab_size, embedding_size, labeler, classifier type
                       # decision threshold, training pcap list + sha256, summary metrics
  dictionary.bin       # same format as working/dict/dictionary.bin (§3)
  embeddings.npy       # [vocab_size, embedding_size] float32, already normalised (embeddings / norm)
  classifier.joblib    # fitted RandomForest or GaussianNB
  metrics.json         # full test report (ROC-AUC, PR-AUC, F1, confusion matrix, PR table)
```

The embeddings are exported from the TF checkpoint to plain `.npy`, so **loading a bundle needs no TensorFlow**: only numpy, scikit-learn, the jar and a JDK. That makes startup take seconds.

**Decision threshold.** The original used `predict()` (threshold 0.5). Attacks are rare, so the bundle stores a threshold chosen on the test set: by default the one with the best F1 on the PR curve, or a target recall (for example 0.95, like the paper's Table 4). `stream` uses this threshold, and `--threshold` overrides it.

### How bundles are made

- `main.py run` and `main.py classifiers` write a bundle at the end when the config sets `model.save_to` (or `--save-model models/<name>`). The bundle contains each classifier listed in the config, with the one in `model.classifier` (default `rfc`) used for inference.
- `main.py export --model models/<name>` builds a bundle from an existing `working/` folder, without retraining.

### Startup choice

Config section (each field can be overridden on the command line):

```yaml
model:
  path: models/unsw_rfc_v1   # bundle to load or create
  startup: auto              # load | train | auto
  classifier: rfc            # which classifier in the bundle to use
  save_to: models/unsw_rfc_v1
```

| `startup` | Behaviour |
|---|---|
| `load` | Load `model.path`. Fail with a clear message if it is missing or incompatible. Nothing is trained |
| `train` | Run the full pipeline (tokens → embeddings → features → classifiers), save the bundle, then continue (for example into `stream`) |
| `auto` | Load the bundle if it exists and is compatible; otherwise train one first. This is the default |

On load, `model_bundle.py` checks: `format_version`; that `ngram`, `offset` and `vocab_size` match the config (a mismatch is an error, because features would be meaningless); that the shapes of `embeddings.npy` and `dictionary.bin` agree; and the scikit-learn version (a mismatch is a warning, since joblib files are not guaranteed portable across versions).

## 7. Streaming mode

`main.py stream` classifies packets as they arrive. With `startup: load` (or `auto` and an existing bundle) it goes straight to classification, with no training.

### Inputs

| Source | How | Example |
|---|---|---|
| stdin | A live capture tool writing pcap to stdout; `PcapStreamReader` reads records as they arrive | `tcpdump -i eth0 -U -w - \| python -m packet2vec.main stream --stdin` (Windows: `dumpcap -i <n> -w -` from Wireshark) |
| Watched folder | New `.pcap` files are processed as they appear (for example from rotating captures, `tcpdump -G 60 -w cap_%s.pcap`); finished files are moved to `processed/` | `stream --watch captures/` |
| Replay | Read existing pcaps in timestamp order, optionally at real-time speed (`--realtime`), for demos and testing with the UNSW pcaps | `stream --replay "pcaps/*.pcap"` |

The Java side does the capture parsing, n-gramming, dictionary lookup and averaging, so live capture needs no native libpcap binding; capture is left to `tcpdump`/`dumpcap`.

### Loop

1. Java `StreamFeaturizer.nextBatch(maxPackets=4096, maxMillis=500)` returns a micro-batch of features plus packet info (as primitive arrays through JPype).
2. Python runs `classifier.predict_proba(X)[:, 1]`, and packets with a score at or above the threshold are flagged.
3. Flagged packets are grouped per flow (5-tuple) over a short window (default 10 s), so one attack produces one alert with a packet count and max score instead of thousands of alerts.
4. Alerts go to the configured sinks: console, JSON Lines file, or the SQLite triage database (new `packet_alerts` table: `window_start, window_end, srcip, sport, dstip, dport, proto, n_packets, max_score, model_name`).
5. Every N seconds a status line prints packets/s, batch latency and alerts/min.

Throughput reference: the paper's single-node pipeline classified about 10.5–11 MB/s with a 10-tree RFC, and slowed sharply with 820 trees. Streaming should use a bundle with a small forest (or GaussianNB). Per-batch timings are logged so this can be checked.

If labels are available (replaying UNSW pcaps), `--evaluate` also labels each packet with `UnswNb15Labeler` and prints running precision/recall.

## 8. Milestones

| # | Milestone | Done when |
|---|---|---|
| M0 | Set up | JDK 17 + Maven installed; `uv sync` with the new Python deps; check the UNSW pcaps (count, sizes, magic, link type = Ethernet) and copy 2–4 of them locally for development |
| M1 | Java: `Pcap`, `Packet`, `PacketInfo`, `NgramOperator` | JUnit tests on hand-built packets pass; n-grams for ~1,000 real packets match a short scapy reference |
| M2 | Java: `CountDictionary`, `ReadPcap` (tokens phase) | `dict/`, `intVector/`, `intVectorVector/`, `pcaps/` are written for the sample pcaps; thread scaling checked (1 vs. 10 threads) |
| M3 | JPype shim + `tokens` and `embeddings` modes | `main.py tokens` and `main.py embeddings` run end to end; the TF code runs on TF 2.x CPU with minimal edits |
| M4 | Java: `Packet2Vec`, `UnswNb15Labeler`; `features` mode | `.h5` feature files written; the label rate per file looks sensible against the UNSW ground truth |
| M5 | `TestPcap` + `classifiers` mode | Reports and ROC/PR plots produced; compare with the paper (ROC-AUC 0.988–0.996, PR-AUC 0.604–0.667 on DARPA-2009) |
| M6 | Model bundles + startup modes | `run --save-model` and `export` write a bundle; a fresh machine with only a JDK, the jar and the Python deps (no TF) loads it with `startup: load`; incompatible bundles are rejected with a clear message |
| M7 | Streaming mode | `stream --replay` over a held-out UNSW pcap produces flow-grouped alerts in SQLite, with running precision/recall from `--evaluate`; `stream --stdin` works with `tcpdump`/`dumpcap` |
| M8 | Full run | Train on half the UNSW pcap files and test on the other half (even/odd, as in the paper); publish the resulting bundle to the Volume; README section on how to run each mode |

## 9. Running on Spark (optional, after M6)

The original runs on one machine with threads, and the port does the same, so it works without Spark. If the full UNSW pcap set (around 100 GB) is too slow on one machine, the per-file parts can be spread over a Spark cluster later. Phase 1 counting, phase 2 translation and phase 4 features are independent per pcap file, so each Spark task can run the same Java classes on one file, with the dictionary counts merged by a `reduceByKey`. Two points to check first: whether the Databricks workspace lets you attach a custom jar (Free Edition is serverless-only and may not), and that the original's embedding and classifier phases are sequential per file anyway.

## 10. Risks

- **Runtime on the full dataset.** Word2vec at 100k steps per file × the number of training files is the slow part, as it was in the paper (they used a DGX). Start with a few files and a smaller `num_steps`.
- **TF1 graph code on TF 2.x.** `tf.compat.v1` still supports `nce_loss`, placeholders and `Saver`, but the checkpoint re-import in `update_model` should be tested early (M3). If it is painful, porting `word2vec.py` to eager TF 2 with `tf.nn.nce_loss` is a small, contained change.
- **Label matching.** UNSW times have second resolution and flows are bidirectional, so some attack packets will be missed or mislabelled. Log the match rate per file.
- **Where the pcaps live.** They are in a Databricks Volume. Running locally means downloading them, so use a subset; running in a Databricks notebook needs a JDK on the driver for JPype (classic clusters have one; serverless is unverified).
