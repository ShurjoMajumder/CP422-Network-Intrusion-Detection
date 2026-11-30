"""Small files stored through Spark: each "blob" is a one-row Parquet table with a single binary column.

On Databricks serverless, Python's /Volumes mount fails unpredictably (e.g. "[Errno 126] Required key not available"
when creating or checking folders), while Spark reads and writes volumes reliably. So the model bundle and the
resume artifacts keep their small files (manifest, dictionary, embeddings, metrics) as blobs written by Spark.
"""
from __future__ import annotations

import json


def _p(path) -> str:
    return str(path).replace("\\", "/")


def write_blob(path, data: bytes) -> None:
    from packet2vec.spark import get_spark

    get_spark().createDataFrame([(bytearray(data),)], "value binary").coalesce(1).write.mode("overwrite") \
        .parquet(_p(path))


def read_blob(path) -> bytes:
    from packet2vec.spark import get_spark

    rows = get_spark().read.parquet(_p(path)).collect()
    if len(rows) != 1:
        raise FileNotFoundError(f"{path}: expected one blob row, found {len(rows)}")
    return bytes(rows[0]["value"])


def blob_exists(path) -> bool:
    try:
        read_blob(path)
        return True
    except Exception:
        return False


def write_json(path, obj) -> None:
    write_blob(path, json.dumps(obj, indent=2).encode("utf-8"))


def read_json(path):
    return json.loads(read_blob(path).decode("utf-8"))
