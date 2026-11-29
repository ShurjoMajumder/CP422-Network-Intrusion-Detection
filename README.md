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

A Java + Python port of [sandialabs/packet2vec](https://github.com/sandialabs/packet2vec), applied to the UNSW-NB15 pcaps. The C++/Boost `ParallelPcap` module is rewritten in Java (`java/parallelpcap`) and called from Python through JPype. The word2vec model (TensorFlow) and the classifiers (scikit-learn) are kept from the original. The design is described in [docs/PACKET2VEC_PLAN.md](docs/PACKET2VEC_PLAN.md).

### Setup

1. Install JDK 17+ and Maven (for example `scoop install openjdk maven`).
2. Build the Java library: `mvn -f java/parallelpcap/pom.xml package` (this also runs the JUnit tests and produces `java/parallelpcap/target/parallelpcap.jar`).
3. Install the Python dependencies: `uv sync --group p2v`.

### Data

Copy some UNSW-NB15 pcaps from the Volume (`.../UNSW-NB15 dataset/pcap files/`) into a training folder and a test folder. Copy the ground truth (`UNSW-NB15_1.csv` .. `_4.csv` and/or `UNSW-NB15_GT.csv`) into a labels folder. Then point `packet2vec/packet2vec_config.yml` (or a copy of it) at those folders. The defaults are `p2v_work/pcaps_train`, `p2v_work/pcaps_test` and `p2v_work/labels`.

For a quick smoke test without the real data, run `uv run python -m packet2vec.synthetic p2v_work`, which writes small made-up pcaps and labels in the same layout.

### Running

```
uv run python -m packet2vec run -c packet2vec/packet2vec_config.yml          # train + test + save a model bundle
uv run python -m packet2vec tokens|embeddings|features|classifiers -c ...    # single phases, as in the original
uv run python -m packet2vec export -c ... --model models/my_model            # bundle an existing working dir
```

`run` writes the intermediate files, test reports (`<clf>_test_report.txt`, `<clf>_metrics.json`) and ROC/PR plots under `working`. It then saves a model bundle to `model.save_to`, a folder containing the dictionary, embeddings, classifiers, thresholds and a manifest. Loading a bundle does not need TensorFlow.

Word2vec trains `num_steps` (100,001 by default, as in the paper) steps per training file, which takes a few minutes per file on CPU. Use `--num-steps 5001` for quick runs.

### Streaming

`stream` classifies packets as they arrive using a saved bundle. `--startup load` uses the bundle only; `train` retrains first; `auto` (the default) loads the bundle if it exists and matches the config, and trains otherwise.

```
uv run python -m packet2vec stream -c ... --startup load --replay p2v_work/pcaps_test --evaluate
tcpdump -i eth0 -U -w - | uv run python -m packet2vec stream -c ... --stdin            # Windows: dumpcap -i <n> -w -
uv run python -m packet2vec stream -c ... --watch captures/                              # e.g. tcpdump -G 60 -w captures/cap_%s.pcap
```

Flagged packets are grouped per flow per `stream.window_seconds` into one alert. Alerts go to the sinks in `stream.sinks`: the console, a JSON Lines file, or the `packet_alerts` table in the SQLite triage database. `--evaluate` labels the packets from the ground truth and prints running precision and recall. `--threshold` overrides the bundle's decision threshold (a number, `best_f1`, or `recall:0.95`).
