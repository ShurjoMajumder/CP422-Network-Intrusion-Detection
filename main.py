"""Run the full pipeline end to end with defaults from config.py:
ingest -> train_kmeans -> score_batch -> stream_portscan.
"""
import ingest
import score_batch
import stream_portscan
import train_kmeans


def main() -> None:
    ingest.main()
    train_kmeans.main()
    score_batch.main()
    stream_portscan.main()

for mod, args in [(ingest, []), (train_kmeans, ["--k", "8"]), (score_batch, []),
                  (stream_portscan, ["--duration", "30", "--checkpoint", f"{V}/work/ckpt"])]:
    sys.argv = [mod.__name__ + ".py", *args]
    mod.main()
