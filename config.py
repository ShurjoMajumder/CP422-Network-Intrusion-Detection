"""Central configuration. Every path is overridable via environment variable."""
import os

from dotenv import load_dotenv
from pyspark.sql import SparkSession

load_dotenv()

# Raw UNSW-NB15 CSVs (UNSW-NB15_1.csv .. _4.csv, no header row). Upload with scripts/hdfs_load.sh.
RAW_GLOB = os.environ.get("IDS_RAW", "hdfs:///data/unsw_nb15/raw/UNSW-NB15_[1-4].csv")
# Cleaned flows (Parquet)
FLOWS_PARQUET = os.environ.get("IDS_FLOWS", "hdfs:///data/unsw_nb15/parquet/flows")
# Fitted PipelineModel + KMeansModel + threshold + metrics
MODEL_DIR = os.environ.get("IDS_MODEL_DIR", "hdfs:///data/unsw_nb15/models/kmeans_v1")
# Incident-triage database: table:<catalog>.<schema> (metastore tables), jdbc:postgresql://host:5432/db,
# or sqlite:///path/to.db (local only). See db.py.
DB_URL = os.environ.get("IDS_DB", "sqlite:///ids_triage.db")
DB_USER = os.environ.get("IDS_DB_USER", "")
DB_PASSWORD = os.environ.get("IDS_DB_PASSWORD", "")
DB_DRIVER = os.environ.get("IDS_DB_DRIVER", "org.postgresql.Driver")

SEED = 42


def get_spark(app_name: str) -> SparkSession:
    """Master/resources come from spark-submit; plain `python x.py` falls back to local[*]."""
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", os.environ.get("IDS_SHUFFLE_PARTITIONS", "64"))
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
