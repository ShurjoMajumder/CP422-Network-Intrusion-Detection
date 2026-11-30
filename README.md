# CP422-Network-Intrusion-Detection

## Local Development Setup Guide

1. Run `git clone https://github.com/ShurjoMajumder/CP422-Network-Intrusion-Detection.git`
2. `cd` Into the project directory
3. Run `uv sync`
4. Run `git checkout -b <new branch name>`

You're now ready to make changes and push code. When done making changes, create a pull request on GitHub for the corresponding branch.

Data paths:

1. CSV files path: `/Volumes/workspace/default/cp422-unsw-nb15/raw/unsw/UNSW-NB15 dataset/CSV Files/`

## Packet2Vec (packet-level detector)

A Java + Python port of [sandialabs/packet2vec](https://github.com/sandialabs/packet2vec), applied to the UNSW-NB15 pcaps. The C++/Boost `ParallelPcap` module is rewritten in Java (`java/parallelpcap`) and called from Python through JPype. Word2vec and the classifiers run on Spark MLlib (`Word2Vec`, `RandomForestClassifier`, Gaussian `NaiveBayes`, `LogisticRegression`, `MultilayerPerceptronClassifier`) instead of the original's TensorFlow and scikit-learn. MLlib's Word2Vec uses hierarchical softmax rather than the paper's NCE loss, but trains in parallel, and its `transform` averages each packet's n-gram vectors, which is the paper's Equation 1. The design is described in [docs/PACKET2VEC_PLAN.md](docs/PACKET2VEC_PLAN.md).

### Setup

1. Install JDK 17+ and Maven (for example `scoop install openjdk maven`).
2. Build the Java library: `mvn -f java/parallelpcap/pom.xml package` (this also runs the JUnit tests and produces `java/parallelpcap/target/parallelpcap.jar`).
3. Install the Python dependencies: `uv sync` (add `--group p2v-local` for a local pyspark).

### Data

Copy some UNSW-NB15 pcaps from the Volume (`.../UNSW-NB15 dataset/pcap files/`) into a training folder and a test folder. Copy the ground truth (`UNSW-NB15_1.csv` .. `_4.csv` and/or `UNSW-NB15_GT.csv`) into a labels folder. Then point `packet2vec/packet2vec_config.yml` (or a copy of it) at those folders. The defaults are `p2v_work/pcaps_train`, `p2v_work/pcaps_test` and `p2v_work/labels`.

The Java reader supports classic pcap files with Ethernet, Linux cooked capture (SLL/SLL2, which the UNSW-NB15 pcaps use) or raw IP link layers. The n-grams always start 24 bytes after the link-layer header: byte 38 for Ethernet, as in the paper, and byte 40 for SLL.

For a quick smoke test without the real data, run `uv run python -m packet2vec.synthetic p2v_work` (add `--link sll` to mimic the UNSW captures), which writes small made-up pcaps and labels in the same layout.

### Running

```
uv run python -m packet2vec run -c packet2vec/packet2vec_config.yml          # train + test + save a model bundle
uv run python -m packet2vec tokens|embeddings|features|classifiers -c ...    # single phases, as in the original
uv run python -m packet2vec export -c ... --model models/my_model            # bundle an existing working dir
```

The phases: `tokens` runs the Java tokenizer on the training pcaps (building the dictionary) and on the test pcaps, then writes one Parquet row per packet (token ids, label, attack category) under `spark_dir`. `embeddings` fits Word2Vec, `features` averages each packet's vectors, and `classifiers` trains and tests the MLlib models. `run` writes test reports (`<clf>_test_report.txt`, `<clf>_metrics.json`) and ROC/PR plots under `working`, then saves a model bundle to `model.save_to`: the dictionary, Word2Vec and classifier models, thresholds and a manifest.

Spark runs on Databricks as is. Locally it needs `uv sync --group p2v-local` and Java 17+; on Windows, Spark also needs Hadoop's `winutils` to write files, so Linux or WSL is easier.

### Streaming

`stream` classifies packets as they arrive using a saved bundle. `--startup load` uses the bundle only; `train` retrains first; `auto` (the default) loads the bundle if it exists and matches the config, and trains otherwise.

```
uv run python -m packet2vec stream -c ... --startup load --replay p2v_work/pcaps_test --evaluate
tcpdump -i eth0 -U -w - | uv run python -m packet2vec stream -c ... --stdin            # Windows: dumpcap -i <n> -w -
uv run python -m packet2vec stream -c ... --watch captures/                              # e.g. tcpdump -G 60 -w captures/cap_%s.pcap
```

Flagged packets are grouped per flow per `stream.window_seconds` into one alert. Alerts go to the sinks in `stream.sinks`: the console, a JSON Lines file, or the `packet_alerts` table in the SQLite triage database. `--evaluate` labels the packets from the ground truth and prints running precision and recall. `--threshold` overrides the bundle's decision threshold (a number, `best_f1`, or `recall:0.95`).

### Running on Databricks

`p2v_databricks.py` (repo root) runs the pipeline from the Git folder without a notebook. It runs on the driver only; Spark isn't used. It takes no command-line arguments: every setting comes from **`p2v_databricks.yml`** next to it. Edit that file, then open `p2v_databricks.py` and press **Run**. The same works as a **Python script** job task. Set the `P2V_CONFIG` environment variable to use a different settings file.

1. Build the jar locally (`mvn -f java/parallelpcap/pom.xml package`) and upload `java/parallelpcap/target/parallelpcap.jar` to `/Volumes/workspace/default/cp422-unsw-nb15/p2v/parallelpcap.jar`. `target/` is git-ignored, so the jar isn't in the Git folder.
2. Dependencies are declared in the script header (`jpype1`, `scikit-learn`, `joblib`, `pyyaml`; Databricks already provides `pyspark` and `pyarrow`). If your environment doesn't pick them up, add them in the serverless **Environment** panel.
3. To train and test, set `mode: run` and choose `train_files`, `test_files` and the `hyper` and `classifiers` settings. Even-numbered pcaps train and odd-numbered ones test, as in the paper.
   To rerun only the later phases (say, new classifier settings), set `start_at: classifiers` (or `embeddings`, `features`): the earlier phases' outputs on the Volume are reused, also on fresh compute. If one classifier fails, the others are still tested and saved.
4. To classify with the saved model, without retraining, set `mode: stream`. `stream.source: replay` replays the held-out test pcaps; `stream.source: watch` with `stream.watch_dir` processes new pcaps as they land in a folder. Keep `hyper` the same as in training.

The script finds the JVM through `JAVA_HOME`, `/usr/lib/jvm`, or `java` on the PATH. It links the chosen pcaps from the Volume into `local` (`/tmp/p2v_work`), or copies them with `stage_pcaps: copy`, and reads the ground truth from the Volume directly. Java hands the tokens to Python in memory, chunk by chunk, and they go straight to Parquet, so nothing large is written to local disk. The Parquet tables and Spark models go to `spark_dir` on the Volume (default `<volume>/p2v/spark/<model_name>`), because serverless Spark can't read the driver's local disk. The bundle is saved to `<volume>/p2v/models/<model_name>/`, reports and plots are copied to `reports/<model_name>/`, and alerts to `alerts/<model_name>/`. The defaults for every setting are listed in `DEFAULTS` at the top of the script, and unknown keys in the YAML are reported as errors.
