import os, sys
sys.path.insert(0, "/Workspace/Shared/.data/unsw_nb15_ids")
V = "/Volumes/workspace/default/cp422-unsw-nb15"
os.environ.update(
    IDS_RAW=f"{V}/raw/<csv_dir>/UNSW-NB15_1.csv",   # one file first; use [1-4] for all
    IDS_FLOWS=f"{V}/work/flows",
    IDS_MODEL_DIR=f"{V}/work/model",
    IDS_DB="sqlite:////tmp/ids_triage.db",           # local disk; SQLite locking is unreliable on volumes
    IDS_SHUFFLE_PARTITIONS="16",
)
import ingest, train_kmeans, score_batch, stream_portscan

for mod, args in [(ingest, []), (train_kmeans, ["--k", "8"]), (score_batch, []),
                  (stream_portscan, ["--duration", "30", "--checkpoint", f"{V}/work/ckpt"])]:
    sys.argv = [mod.__name__ + ".py", *args]
    mod.main()
