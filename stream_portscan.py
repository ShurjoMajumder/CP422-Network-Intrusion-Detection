"""Stage 4: simulated real-time port-scan detection (Spark Structured Streaming).

Source: built-in `rate` generator. Every `--scan-every`-th event comes from one of `--n-scanners`
scanner IPs sweeping sequential destination ports; the rest is background traffic from `--n-normal` hosts.
Detection: 1-second tumbling event-time window per srcip; alert when connections > `--threshold`.
Alerts go to the `alerts` table (upsert on (window_start, srcip)) and to the console.

Usage: spark-submit stream_portscan.py [--rate 1000 --scan-every 5 --threshold 100 --duration 30]
"""
import argparse
import tempfile

from pyspark.sql import functions as F

import config
import db


def simulate(spark, rate: int, scan_every: int, n_scanners: int, n_normal: int):
    v = F.col("value")
    is_scan = (v % scan_every) == 0
    k = (v / scan_every).cast("long")  # per-scanner event counter
    srcip = F.when(is_scan, F.concat(F.lit("59.166.0."), (k % n_scanners).cast("string"))) \
             .otherwise(F.concat(F.lit("10.0.0."), (v % n_normal).cast("string")))
    dsport = F.when(is_scan, (k % 65535) + 1) \
              .otherwise(F.element_at(F.array(F.lit(80), F.lit(443), F.lit(53), F.lit(22)), (F.pmod(v, F.lit(4)) + 1).cast("int")))
    return (
        spark.readStream.format("rate").option("rowsPerSecond", rate).option("numPartitions", 2).load()
        .select(
            F.col("timestamp").alias("event_time"),
            srcip.alias("srcip"),
            F.concat(F.lit("149.171.126."), (v % 10).cast("string")).alias("dstip"),
            dsport.cast("long").alias("dsport"),
        )
    )


def main(
    rate: int = 1000,
    scan_every: int = 5,
    n_scanners: int = 1,
    n_normal: int = 200,
    threshold: int = 100,
    watermark: str = "2 seconds",
    duration: int = 30,
    db_url: str = config.DB_URL,
    checkpoint: str = "",
) -> None:
    spark = config.get_spark("ids-stream-portscan")
    spark.sparkContext.setLogLevel("WARN")
    db.init_db(db_url)

    events = simulate(spark, rate, scan_every, n_scanners, n_normal)
    alerts = (
        events.withWatermark("event_time", watermark)
        .groupBy(F.window("event_time", "1 second"), "srcip")
        .agg(
            F.count("*").alias("conn_count"),
            F.approx_count_distinct("dsport").alias("distinct_dports"),
            F.approx_count_distinct("dstip").alias("distinct_dstips"),
        )
        .where(F.col("conn_count") > threshold)
        .select(
            F.date_format("window.start", "yyyy-MM-dd HH:mm:ss").alias("window_start"),
            F.date_format("window.end", "yyyy-MM-dd HH:mm:ss").alias("window_end"),
            "srcip", "conn_count", "distinct_dports", "distinct_dstips",
            F.when(F.col("conn_count") >= 3 * threshold, "high").otherwise("medium").alias("severity"),
            F.date_format(F.current_timestamp(), "yyyy-MM-dd HH:mm:ss").alias("created_at"),
        )
    )

    def sink(batch_df, batch_id):
        if batch_df.isEmpty():
            return
        batch_df.show(truncate=False)
        db.write_df(batch_df, "alerts", db_url, mode="append", merge_keys=("window_start", "srcip"))

    q = (
        alerts.writeStream.outputMode("append")  # window emitted once, after watermark passes it
        .foreachBatch(sink)
        .option("checkpointLocation", checkpoint or tempfile.mkdtemp(prefix="ids_ckpt_"))
        .trigger(processingTime="2 seconds")
        .start()
    )
    q.awaitTermination(duration)
    q.stop()
    # spark.stop()


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=int, default=1000, help="total events/sec")
    ap.add_argument("--scan-every", type=int, default=5, help="1 of N events is scanner traffic")
    ap.add_argument("--n-scanners", type=int, default=1)
    ap.add_argument("--n-normal", type=int, default=200)
    ap.add_argument("--threshold", type=int, default=100, help="alert when conn/sec per srcip > threshold")
    ap.add_argument("--watermark", default="2 seconds")
    ap.add_argument("--duration", type=int, default=30, help="seconds to run")
    ap.add_argument("--db", dest="db_url", default=config.DB_URL)
    ap.add_argument("--checkpoint", default="")
    return ap.parse_args()


if __name__ == "__main__":
    main(**vars(_parse_args()))
