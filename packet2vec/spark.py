"""SparkSession for the MLlib phases: the active Databricks session there, local[*] elsewhere.

Locally, Spark needs Java 17+ and, on Windows, Hadoop's winutils to write files; Linux or WSL is easier.
Set P2V_SPARK_MASTER (default local[*]) and P2V_SPARK_DRIVER_MEMORY (default 4g) to tune a local session.
"""
from __future__ import annotations

import os
import sys


def on_databricks() -> bool:
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


def get_spark():
    from pyspark.sql import SparkSession

    active = SparkSession.getActiveSession()
    if active is not None:
        return active
    if on_databricks():
        return SparkSession.builder.getOrCreate()
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    return (SparkSession.builder.master(os.environ.get("P2V_SPARK_MASTER", "local[*]"))
            .appName("packet2vec")
            .config("spark.ui.enabled", "false")
            .config("spark.driver.memory", os.environ.get("P2V_SPARK_DRIVER_MEMORY", "4g"))
            .config("spark.sql.session.timeZone", "UTC")
            .getOrCreate())
