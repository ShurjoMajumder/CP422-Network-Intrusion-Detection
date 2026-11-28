"""Stage 1: raw CSV (HDFS) -> typed, cleaned Parquet (HDFS).

Usage: spark-submit ingest.py [--raw GLOB] [--out PATH]
"""
import argparse

from pyspark.sql import DataFrame, functions as F

import config
from schema import DOUBLE_COLS, LONG_COLS, PORT_COLS, STR_COLS, read_raw


def clean(raw: DataFrame) -> DataFrame:
    cols = [F.trim(F.col(c)).alias(c) for c in STR_COLS if c != "attack_cat"]
    cols.append(
        F.expr(
            "CASE WHEN attack_cat IS NULL OR trim(attack_cat) = '' THEN 'Normal' "
            "WHEN trim(attack_cat) = 'Backdoor' THEN 'Backdoors' "
            "ELSE trim(attack_cat) END"
        ).alias("attack_cat")
    )
    for c in PORT_COLS:  # decimal | hex | '-' -> bigint / NULL
        cols.append(
            F.expr(
                f"CASE WHEN trim(`{c}`) RLIKE '^0[xX][0-9a-fA-F]+$' "
                f"THEN try_cast(conv(substring(trim(`{c}`), 3), 16, 10) AS BIGINT) "
                f"ELSE try_cast(trim(`{c}`) AS BIGINT) END"
            ).alias(c)
        )
    cols += [F.expr(f"try_cast(trim(`{c}`) AS DOUBLE)").alias(c) for c in DOUBLE_COLS]
    cols += [F.expr(f"try_cast(trim(`{c}`) AS BIGINT)").alias(c) for c in LONG_COLS]
    df = raw.select(*cols)
    df = (
        df.where(F.col("label").isNotNull() & F.col("stime").isNotNull())
        .withColumn("stime", F.timestamp_seconds("stime"))
        .withColumn("ltime", F.timestamp_seconds("ltime"))
    )
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=config.RAW_GLOB)
    ap.add_argument("--out", default=config.FLOWS_PARQUET)
    a = ap.parse_args()

    spark = config.get_spark("ids-ingest")
    df = clean(read_raw(spark, a.raw))
    df.write.mode("overwrite").parquet(a.out)

    out = spark.read.parquet(a.out)
    print(f"rows written: {out.count()}")
    out.groupBy("attack_cat").count().orderBy(F.desc("count")).show(20, truncate=False)
    spark.stop()


if __name__ == "__main__":
    main()
