"""UNSW-NB15 raw CSV schema (49 columns, column order per NUSW-NB15_features.csv).

The raw files UNSW-NB15_1..4.csv have no header row, so names are applied positionally.
Notes on normalisation vs. the feature table: all names lower-cased; 'ct_src_ ltm' -> ct_src_ltm.
"""
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import StringType, StructField, StructType

COLUMNS = [
    "srcip", "sport", "dstip", "dsport", "proto", "state", "dur", "sbytes", "dbytes",
    "sttl", "dttl", "sloss", "dloss", "service", "sload", "dload", "spkts", "dpkts",
    "swin", "dwin", "stcpb", "dtcpb", "smeansz", "dmeansz", "trans_depth", "res_bdy_len",
    "sjit", "djit", "stime", "ltime", "sintpkt", "dintpkt", "tcprtt", "synack", "ackdat",
    "is_sm_ips_ports", "ct_state_ttl", "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd",
    "ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm",
    "ct_dst_sport_ltm", "ct_dst_src_ltm", "attack_cat", "label",
]
assert len(COLUMNS) == 49

STR_COLS = ["srcip", "dstip", "proto", "state", "service", "attack_cat"]
PORT_COLS = ["sport", "dsport"]  # may be decimal, hex (0x...), or '-' in the raw files
DOUBLE_COLS = ["dur", "sload", "dload", "sjit", "djit", "sintpkt", "dintpkt", "tcprtt", "synack", "ackdat"]
LONG_COLS = [
    c for c in COLUMNS
    if c not in STR_COLS + PORT_COLS + DOUBLE_COLS
]  # includes stime/ltime (epoch seconds) and label


def read_raw(spark: SparkSession, path: str) -> DataFrame:
    """Read headerless CSVs as all-string (defensive: raw files contain mixed/dirty values)."""
    schema = StructType([StructField(c, StringType(), True) for c in COLUMNS])
    return spark.read.csv(path, header=False, schema=schema, mode="PERMISSIVE")
