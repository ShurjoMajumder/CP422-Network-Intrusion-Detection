# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
"""Run the full pipeline end to end with defaults from config.py:
ingest -> train_kmeans -> score_batch -> stream_portscan.
"""
import sys
import ingest
import score_batch
import stream_portscan
import train_kmeans 
import stream_kmeans

def main() -> None:
    ingest.main()
    train_kmeans.main()
    stream_kmeans.main()
    score_batch.main()
    # stream_portscan.main()

if __name__ == "__main__":
    main()
