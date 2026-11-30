# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
"""Run the full pipeline end to end with defaults from config.py:
ingest -> train_kmeans -> stream_kmeans -> score_batch -> stream_p2v_classifiers.

stream_p2v_classifiers streams pcaps through the trained packet2vec classifiers (settings in p2v_databricks.yml;
train them first with p2v_databricks.py, mode: run).
"""
import sys
import ingest
import score_batch
import stream_portscan
import train_kmeans 
import stream_kmeans
import stream_p2v_classifiers
import random as rng

def main() -> None:
    ingest.main()
    # train_kmeans.main()
    stream_kmeans.main(table=f"workspace.default.stream_anomalies_{rng.randint(0, 1_000_000_000)}", )
    score_batch.main()
    stream_p2v_classifiers.main()
    # stream_portscan.main()

if __name__ == "__main__":
    main()
