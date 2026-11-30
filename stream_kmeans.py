"""Stage 5: streaming anomaly detection with the trained K-Means model (Spark Structured Streaming).

Built from stream_portscan.py. Where that script flags a source IP with a fixed connections-per-second rule, this one
runs every incoming flow through the K-Means model from train_kmeans.py and logs the anomalous flows to a catalog table.

How the stream works
  1. Land: new flow records are written as Parquet files into a landing folder (one file = one micro-batch).
       --source replay     real UNSW-NB15 flows sampled from the cleaned Parquet written by ingest.py
       --source synthetic  injected port-scan and DoS flows over normal background traffic (real label-0 flows
                           by default, or fully generated with --background generated)
       --source none       land nothing; only process files already in the landing folder
  2. Stream: Structured Streaming reads the landing folder (maxFilesPerTrigger files per micro-batch).
  3. Classify: each flow gets the same features as training (features.add_features + the fitted PipelineModel),
     then its distance to the nearest K-Means centroid. Distance > the saved threshold means anomalous.
  4. Log: anomalous flows are appended to a Delta table in the metastore (default workspace.default.stream_anomalies).
     The table is created up front if it doesn't exist. The checkpoint makes each landed file count exactly once.

Serverless compute only allows the availableNow trigger (processingTime raises INFINITE_STREAMING_TRIGGER_NOT_SUPPORTED),
so the default is availableNow: process everything that has landed, then stop. On a classic cluster you can pass
--trigger "2 seconds" --duration 60 to keep it running.

Why the model is applied as column expressions: the fitted StringIndexer / OneHotEncoder / StandardScaler / K-Means
parameters are read from the saved models once, and the transform is rebuilt from plain Spark SQL expressions. That keeps
the streaming plan free of MLlib objects and Python UDFs, which is the safe option on serverless (Spark Connect).
`--verify` checks the expressions against PipelineModel + KMeansModel on a sample before streaming starts.

Usage (Databricks: open this file in the Git folder and press Run; settings come from env vars or the defaults below)
  python stream_kmeans.py --source synthetic --rows 20000 --batches 5
  python stream_kmeans.py --source replay --rows 50000 --batches 10
"""
from __future__ import annotations

import argparse
import os
import sys
import uuid

from pyspark.sql import Column, DataFrame, SparkSession, functions as F

import config
from features import CAT_COLS, LINEAR_FEATURES, LOG_FEATURES, add_features
from scoring import load_json

VOLUME = os.environ.get("IDS_VOLUME", "/Volumes/workspace/default/cp422-unsw-nb15")
DEFAULT_TABLE = os.environ.get("IDS_STREAM_TABLE", "workspace.default.stream_anomalies")

# Columns each landed record carries: what add_features() needs, plus the fields shown in the anomaly table.
STREAM_SCHEMA = [
    ("srcip", "string"), ("sport", "bigint"), ("dstip", "string"), ("dsport", "bigint"),
    ("proto", "string"), ("state", "string"), ("service", "string"),
    ("dur", "double"), ("sbytes", "bigint"), ("dbytes", "bigint"), ("sttl", "bigint"), ("dttl", "bigint"),
    ("sloss", "bigint"), ("dloss", "bigint"), ("sload", "double"), ("dload", "double"),
    ("spkts", "bigint"), ("dpkts", "bigint"), ("smeansz", "bigint"), ("dmeansz", "bigint"),
    ("sjit", "double"), ("djit", "double"), ("sintpkt", "double"), ("dintpkt", "double"), ("tcprtt", "double"),
    ("stime", "timestamp"), ("attack_cat", "string"), ("label", "int"),
    ("source", "string"), ("run_id", "string"),
]

# The anomaly table. Byte/packet counts and dur are the original values, not the log-transformed model inputs.
TABLE_COLUMNS = [
    ("detected_at", "timestamp"), ("run_id", "string"), ("source", "string"),
    ("stime", "timestamp"), ("srcip", "string"), ("sport", "bigint"), ("dstip", "string"), ("dsport", "bigint"),
    ("proto", "string"), ("state", "string"), ("service", "string"),
    ("dur", "double"), ("sbytes", "bigint"), ("dbytes", "bigint"), ("spkts", "bigint"), ("dpkts", "bigint"),
    ("cluster", "int"), ("anomaly_score", "double"), ("threshold", "double"),
    ("attack_cat", "string"), ("label", "int"),
]
DISPLAY_RAW = ["dur", "sbytes", "dbytes", "spkts", "dpkts"]  # add_features() overwrites these with log1p values


def _cast_to(df: DataFrame, schema) -> DataFrame:
    return df.select(*[F.col(c).cast(t).alias(c) for c, t in schema])


def _ddl(schema) -> str:
    return ", ".join(f"`{c}` {t}" for c, t in schema)


# ---------------------------------------------------------------------------------------------------------------
# Model -> column expressions
# ---------------------------------------------------------------------------------------------------------------

class KMeansScorer:
    """The fitted feature pipeline + K-Means model, rebuilt as Spark SQL column expressions.

    Matches pipeline stages from features.build_pipeline():
      StringIndexer(handleInvalid=keep)  -> index of the label, or len(labels) for unseen values
      OneHotEncoder(dropLast=False, handleInvalid=keep) -> one block per categorical column
      VectorAssembler(LOG_FEATURES + LINEAR_FEATURES + one-hot blocks)
      StandardScaler(withMean, withStd)  -> (x - mean) / std, 0 where std == 0 (as Spark does)
    and scoring.add_scores(): Euclidean distance to the nearest centroid (the centroid K-Means assigns).
    """

    def __init__(self, pipeline_model, kmeans_model, threshold: float):
        stages = pipeline_model.stages
        indexer, encoder, assembler, scaler = stages  # same order as features.build_pipeline()
        self.labels = [list(x) for x in indexer.labelsArray]
        sizes = list(encoder.categorySizes)
        keep = encoder.getHandleInvalid() == "keep"
        drop_last = encoder.getDropLast()
        self.block = [s + (1 if keep else 0) - (1 if drop_last else 0) for s in sizes]
        self.numeric = list(assembler.getInputCols())[: len(LOG_FEATURES) + len(LINEAR_FEATURES)]
        self.mean = [float(x) for x in scaler.mean.toArray()]
        self.std = [float(x) for x in scaler.std.toArray()]
        self.with_mean, self.with_std = scaler.getWithMean(), scaler.getWithStd()
        self.centers = [[float(x) for x in c] for c in kmeans_model.clusterCenters()]
        self.threshold = float(threshold)
        dim = len(self.numeric) + sum(self.block)
        if dim != len(self.mean) or dim != len(self.centers[0]):
            raise ValueError(f"feature size mismatch: pipeline gives {dim}, scaler has {len(self.mean)}, "
                             f"centroids have {len(self.centers[0])}")
        self.dim = dim

    def _raw_vector(self) -> list[Column]:
        cols = [F.col(c).cast("double") for c in self.numeric]
        for c, labels, size in zip(CAT_COLS, self.labels, self.block):
            # StringIndexer: label position, unseen -> len(labels). Then one-hot of that index.
            idx = F.coalesce(F.array_position(F.array(*[F.lit(x) for x in labels]), F.col(c).cast("string")) - 1,
                             F.lit(-1))
            idx = F.when(idx < 0, F.lit(len(labels))).otherwise(idx)
            cols += [F.when(idx == j, F.lit(1.0)).otherwise(F.lit(0.0)) for j in range(size)]
        return cols

    def _scaled_vector(self) -> list[Column]:
        out = []
        for x, m, s in zip(self._raw_vector(), self.mean, self.std):
            v = x - F.lit(m) if self.with_mean else x
            if self.with_std:
                v = v / F.lit(s) if s != 0.0 else F.lit(0.0)
            out.append(v)
        return out

    def score(self, feat_df: DataFrame) -> DataFrame:
        """Input: add_features() output. Adds cluster, anomaly_score, is_anomaly."""
        df = feat_df.withColumn("_f", F.array(*self._scaled_vector()))
        dists = []
        for c in self.centers:
            sq = F.zip_with(F.col("_f"), F.array(*[F.lit(x) for x in c]), lambda a, b: (a - b) * (a - b))
            dists.append(F.sqrt(F.aggregate(sq, F.lit(0.0), lambda acc, x: acc + x)))
        df = df.withColumn("_d", F.array(*dists)).withColumn("anomaly_score", F.array_min("_d"))
        df = df.withColumn("cluster", (F.array_position("_d", F.col("anomaly_score")) - 1).cast("int"))
        return df.withColumn("is_anomaly", F.col("anomaly_score") > F.lit(self.threshold)).drop("_f", "_d")


def load_scorer(spark: SparkSession, model_dir: str) -> KMeansScorer:
    from pyspark.ml import PipelineModel
    from pyspark.ml.clustering import KMeansModel

    threshold = load_json(spark, f"{model_dir}/metrics_json")["threshold"]
    return KMeansScorer(PipelineModel.load(f"{model_dir}/pipeline"), KMeansModel.load(f"{model_dir}/kmeans"), threshold)


def verify_scorer(spark: SparkSession, model_dir: str, scorer: KMeansScorer, sample: DataFrame, tol: float = 1e-6) -> None:
    """Compares the expression scorer with PipelineModel + KMeansModel (scoring.add_scores) on a sample."""
    from pyspark.ml import PipelineModel
    from pyspark.ml.clustering import KMeansModel

    from scoring import add_scores

    pipe = PipelineModel.load(f"{model_dir}/pipeline")
    km = KMeansModel.load(f"{model_dir}/kmeans")
    base = add_features(sample.limit(2000)).withColumn("_rid", F.monotonically_increasing_id()).cache()
    ref = add_scores(pipe.transform(base), km, scorer.threshold).select("_rid", F.col("anomaly_score").alias("ref"),
                                                                          F.col("cluster").alias("ref_cluster"))
    ours = scorer.score(base).select("_rid", "anomaly_score", "cluster")
    j = ours.join(ref, "_rid")
    bad = j.where((F.abs(F.col("anomaly_score") - F.col("ref")) > tol)).count()
    n = j.count()
    if bad:
        j.where(F.abs(F.col("anomaly_score") - F.col("ref")) > tol).show(5)
        raise SystemExit(f"[verify] {bad} of {n} rows differ from PipelineModel + KMeansModel; not streaming")
    print(f"[verify] expression scorer matches PipelineModel + KMeansModel on {n} rows", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# Sources: write new records into the landing folder
# ---------------------------------------------------------------------------------------------------------------

def replay_flows(spark: SparkSession, flows: str, rows: int, seed: int) -> DataFrame:
    """A random sample of ~`rows` real flows (normal and attack) from the cleaned UNSW-NB15 Parquet."""
    df = spark.read.parquet(flows)
    total = df.count()
    frac = min(1.0, rows / max(total, 1) * 1.1)
    return df.sample(False, frac, seed).limit(rows).withColumn("source", F.lit("replay"))


def synthetic_flows(spark: SparkSession, rows: int, scan_every: int, dos_every: int, n_scanners: int,
                    n_normal: int, seed: int, background: DataFrame | None = None) -> DataFrame:
    """Simulated traffic with every column the model needs.

    Like stream_portscan.simulate(): 1 in `scan_every` records is a scanner sweeping sequential ports, 1 in `dos_every`
    is a DoS flood, the rest is background traffic from `n_normal` hosts.

    background: real flows to draw the normal traffic from (only label 0 rows are used; IPs and times are replaced).
    Generated normal traffic only roughly follows UNSW-NB15, so the model may flag much of it; real background avoids
    that. None = generate the background too.
    """
    v = F.col("id")
    r = lambda i: F.rand(seed + i)  # noqa: E731  independent uniform [0, 1) per column
    is_scan = (v % scan_every) == 0
    is_dos = ~is_scan & ((v % dos_every) == 1) if dos_every > 0 else F.lit(False)
    kind = F.when(is_scan, "scan").when(is_dos, "dos").otherwise("normal")
    k = (v / scan_every).cast("long")
    base = spark.range(rows).withColumn("kind", kind)

    def pick(normal, scan, dos):
        return F.when(F.col("kind") == "scan", scan).when(F.col("kind") == "dos", dos).otherwise(normal)

    df = base.select(
        F.when(F.col("kind") == "scan", F.concat(F.lit("175.45.176."), (k % n_scanners).cast("string")))
         .when(F.col("kind") == "dos", F.lit("175.45.176.99"))
         .otherwise(F.concat(F.lit("59.166.0."), (v % n_normal).cast("string"))).alias("srcip"),
        (F.floor(r(1) * 64511) + 1024).cast("bigint").alias("sport"),
        F.concat(F.lit("149.171.126."), (v % 10).cast("string")).alias("dstip"),
        pick(F.element_at(F.array(*[F.lit(p) for p in (80, 443, 53, 22, 25)]), (F.pmod(v, F.lit(5)) + 1).cast("int")),
             (k % 65535) + 1, F.lit(80)).cast("bigint").alias("dsport"),
        pick(F.when(r(2) < 0.8, "tcp").otherwise("udp"), F.lit("tcp"), F.lit("tcp")).alias("proto"),
        pick(F.when(r(3) < 0.75, "FIN").otherwise("CON"), F.lit("INT"), F.lit("INT")).alias("state"),
        pick(F.element_at(F.array(*[F.lit(s) for s in ("http", "-", "dns", "ssh", "smtp")]),
                          (F.pmod(v, F.lit(5)) + 1).cast("int")), F.lit("-"), F.lit("http")).alias("service"),
        pick(-F.log(1 - r(4)) * 0.8, r(4) * 0.0005, 1.0 + r(4) * 4.0).alias("dur"),
        pick(F.exp(6.5 + r(5) * 3), 40 + r(5) * 30, 20000 + r(5) * 200000).cast("bigint").alias("sbytes"),
        pick(F.exp(6.5 + r(6) * 4), F.lit(0), r(6) * 500).cast("bigint").alias("dbytes"),
        pick(F.element_at(F.array(F.lit(31), F.lit(62)), (F.pmod(v, F.lit(2)) + 1).cast("int")),
             F.lit(254), F.lit(254)).cast("bigint").alias("sttl"),
        pick(F.element_at(F.array(F.lit(29), F.lit(252)), (F.pmod(v, F.lit(2)) + 1).cast("int")),
             F.lit(0), F.lit(0)).cast("bigint").alias("dttl"),
        pick(F.floor(r(7) * 3), F.lit(0), F.floor(r(7) * 50)).cast("bigint").alias("sloss"),
        pick(F.floor(r(8) * 3), F.lit(0), F.lit(0)).cast("bigint").alias("dloss"),
        pick(F.floor(10 + r(9) * 60), F.lit(1), F.floor(300 + r(9) * 2000)).cast("bigint").alias("spkts"),
        pick(F.floor(10 + r(10) * 60), F.lit(0), F.floor(r(10) * 5)).cast("bigint").alias("dpkts"),
        pick(r(11) * 0.05, F.lit(0.0), r(11) * 0.5).alias("sjit"),
        pick(r(12) * 0.05, F.lit(0.0), F.lit(0.0)).alias("djit"),
        pick(r(13) * 50, F.lit(0.0), r(13) * 2).alias("sintpkt"),
        pick(r(14) * 50, F.lit(0.0), F.lit(0.0)).alias("dintpkt"),
        pick(r(15) * 0.1, F.lit(0.0), F.lit(0.0)).alias("tcprtt"),
        (F.current_timestamp() + F.make_interval(secs=(v / 1000.0))).alias("stime"),
        pick(F.lit("Normal"), F.lit("Reconnaissance"), F.lit("DoS")).alias("attack_cat"),
        pick(F.lit(0), F.lit(1), F.lit(1)).alias("label"),
    )
    df = (df.withColumn("sload", F.col("sbytes") * 8 / F.greatest(F.col("dur"), F.lit(1e-6)))
            .withColumn("dload", F.col("dbytes") * 8 / F.greatest(F.col("dur"), F.lit(1e-6)))
            .withColumn("smeansz", (F.col("sbytes") / F.greatest(F.col("spkts"), F.lit(1))).cast("bigint"))
            .withColumn("dmeansz", (F.col("dbytes") / F.greatest(F.col("dpkts"), F.lit(1))).cast("bigint")))
    if background is not None:
        n_bg = df.where(F.col("label") == 0).count()
        normal = background.where(F.col("label") == 0)
        frac = min(1.0, n_bg / max(normal.count(), 1) * 1.2)
        normal = (normal.sample(False, frac, seed).limit(n_bg)
                  .withColumn("_i", F.monotonically_increasing_id())
                  .withColumn("srcip", F.concat(F.lit("59.166.0."), (F.col("_i") % n_normal).cast("string")))
                  .withColumn("stime", F.current_timestamp() + F.make_interval(secs=F.rand(seed + 99) * (rows / 1000.0)))
                  .withColumn("attack_cat", F.lit("Normal")).drop("_i"))
        df = df.where(F.col("label") == 1).unionByName(_cast_to(normal, [(c, t) for c, t in STREAM_SCHEMA
                                                                           if c not in ("source", "run_id")]))
    return df.withColumn("source", F.lit("synthetic"))


def land(df: DataFrame, landing: str, batches: int, run_id: str) -> int:
    """Appends `df` to the landing folder as `batches` Parquet files (each file becomes one micro-batch)."""
    out = _cast_to(df.withColumn("run_id", F.lit(run_id)), STREAM_SCHEMA)
    out = out.repartition(max(1, batches)).cache()
    n = out.count()
    out.write.mode("append").parquet(landing)
    out.unpersist()
    return n


# ---------------------------------------------------------------------------------------------------------------
# Sink: the anomaly table in the metastore
# ---------------------------------------------------------------------------------------------------------------

def ensure_table(spark: SparkSession, table: str) -> None:
    """Creates the Delta table if needed, and checks an existing one has the expected columns."""
    fmt = os.environ.get("IDS_TABLE_FORMAT", "DELTA")  # DELTA on Databricks; override only for local testing
    spark.sql(f"CREATE TABLE IF NOT EXISTS {table} ({_ddl(TABLE_COLUMNS)}) USING {fmt} "
              "COMMENT 'Anomalous flows flagged by stream_kmeans.py (K-Means distance > threshold)'")
    have = {f.name.lower(): f.dataType.simpleString() for f in spark.table(table).schema.fields}
    missing = [f"{c} {t}" for c, t in TABLE_COLUMNS if have.get(c) != t]
    if missing:
        raise SystemExit(f"{table} exists but its columns don't match (missing or different type: "
                         f"{', '.join(missing)}). Use another --table or drop it.")
    print(f"[sink] logging anomalies to {table}", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------

def _require(path: str, what: str, hint: str) -> None:
    if "://" in path or path.startswith("dbfs:"):
        return  # remote URI: let Spark report it
    if not os.path.exists(path):
        raise SystemExit(f"{what} not found at {path}. {hint}")


def main(
    source: str = "synthetic",
    model_dir: str = os.environ.get("IDS_MODEL_DIR", f"{VOLUME}/models/kmeans_v1"),
    flows: str = os.environ.get("IDS_FLOWS", f"{VOLUME}/parquet/flows"),
    table: str = DEFAULT_TABLE,
    stream_dir: str = os.environ.get("IDS_STREAM_DIR", f"{VOLUME}/stream"),
    rows: int = 20000,
    batches: int = 5,
    files_per_trigger: int = 1,
    scan_every: int = 20,
    dos_every: int = 50,
    n_scanners: int = 2,
    n_normal: int = 200,
    trigger: str = "availableNow",
    duration: int = 60,
    verify: bool = True,
    reset: bool = False,
    background: str = "real",
    seed: int = config.SEED,
) -> None:
    if source not in ("replay", "synthetic", "none"):
        raise SystemExit(f"--source must be replay, synthetic or none, not {source!r}")
    spark = config.get_spark("ids-stream-kmeans")
    landing, checkpoint = f"{stream_dir}/landing", f"{stream_dir}/checkpoints/{table.replace('.', '_')}"
    run_id = uuid.uuid4().hex[:12]
    print(f"[stream] run {run_id}: source={source}, model={model_dir}, table={table}", flush=True)

    _require(f"{model_dir}/pipeline", "K-Means feature pipeline", "Run train_kmeans.py first or set --model-dir / IDS_MODEL_DIR.")
    _require(f"{model_dir}/kmeans", "K-Means model", "Run train_kmeans.py first or set --model-dir / IDS_MODEL_DIR.")
    if source == "replay" or (source == "synthetic" and background == "real"):
        _require(flows, "Cleaned flows Parquet", "Run ingest.py first or set --flows / IDS_FLOWS "
                 "(or use --background generated for synthetic).")

    if reset:  # start over: forget processed files and remove landed ones
        import shutil
        for p in (landing, checkpoint):
            if os.path.exists(p):
                shutil.rmtree(p)
        print("[stream] reset: landing folder and checkpoint removed", flush=True)

    scorer = load_scorer(spark, model_dir)
    print(f"[model] k={len(scorer.centers)}, {scorer.dim} features, threshold={scorer.threshold:.4f}", flush=True)
    ensure_table(spark, table)

    # 1. Land new records
    if source == "replay":
        new = replay_flows(spark, flows, rows, seed)
    elif source == "synthetic":
        bg = spark.read.parquet(flows) if background == "real" else None
        new = synthetic_flows(spark, rows, scan_every, dos_every, n_scanners, n_normal, seed, bg)
    else:
        new = None
    if new is not None:
        if verify:
            verify_scorer(spark, model_dir, scorer, _cast_to(new.withColumn("run_id", F.lit(run_id)), STREAM_SCHEMA))
        n = land(new, landing, batches, run_id)
        print(f"[source] landed {n} {source} records as {batches} file(s) in {landing}", flush=True)
    if not os.path.exists(landing):
        raise SystemExit(f"nothing to stream: {landing} is empty (use --source replay or synthetic)")

    # 2. Stream -> 3. classify -> 4. log
    events = (spark.readStream.schema(_ddl(STREAM_SCHEMA)).option("maxFilesPerTrigger", files_per_trigger)
              .parquet(landing))
    kept = events.withColumns({f"raw_{c}": F.col(c) for c in DISPLAY_RAW})
    scored = scorer.score(add_features(kept)).where("is_anomaly")
    out = scored.select(
        F.current_timestamp().alias("detected_at"), "run_id", "source", "stime", "srcip", "sport", "dstip", "dsport",
        "proto", "state", "service", *[F.col(f"raw_{c}").alias(c) for c in DISPLAY_RAW],
        "cluster", "anomaly_score", F.lit(scorer.threshold).alias("threshold"), "attack_cat", "label",
    )
    w = (_cast_to(out, TABLE_COLUMNS).writeStream.outputMode("append")
         .option("checkpointLocation", checkpoint).queryName("kmeans_anomalies"))
    w = w.trigger(availableNow=True) if trigger == "availableNow" else w.trigger(processingTime=trigger)
    q = w.toTable(table)
    if trigger == "availableNow":
        q.awaitTermination()
    else:
        q.awaitTermination(duration)
        q.stop()

    # On serverless the last progress record can have numInputRows = None, so treat missing/None as 0.
    def _rows(p) -> int:
        try:
            return int(p.get("numInputRows") or 0)
        except Exception:  # progress format differs between Spark versions; never fail the run over a log line
            return 0

    batches_done = [p for p in (q.recentProgress or []) if _rows(p) > 0]
    rows_in = sum(_rows(p) for p in batches_done)
    print(f"[stream] {len(batches_done)} micro-batch(es), {rows_in} flows classified", flush=True)
    summarize(spark, table, run_id)


def summarize(spark: SparkSession, table: str, run_id: str) -> None:
    t = spark.table(table).where(F.col("run_id") == run_id)
    n = t.count()
    print(f"[sink] {n} anomalous flows from run {run_id} in {table}", flush=True)
    if n:
        t.groupBy("source", "attack_cat").agg(F.count("*").alias("flagged"),
                                              F.round(F.avg("anomaly_score"), 3).alias("avg_score")) \
            .orderBy(F.desc("flagged")).show(20, truncate=False)
        t.orderBy(F.desc("anomaly_score")).select("stime", "srcip", "dstip", "dsport", "proto", "state",
                                                  "anomaly_score", "attack_cat").show(10, truncate=False)


def _parse_args(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", choices=["replay", "synthetic", "none"], default=os.environ.get("IDS_STREAM_SOURCE", "synthetic"))
    ap.add_argument("--model-dir", default=os.environ.get("IDS_MODEL_DIR", f"{VOLUME}/models/kmeans_v1"))
    ap.add_argument("--flows", default=os.environ.get("IDS_FLOWS", f"{VOLUME}/parquet/flows"), help="replay: cleaned flows Parquet")
    ap.add_argument("--table", default=DEFAULT_TABLE, help="catalog.schema.table for anomalous flows")
    ap.add_argument("--stream-dir", default=os.environ.get("IDS_STREAM_DIR", f"{VOLUME}/stream"),
                    help="holds landing/ and checkpoints/")
    ap.add_argument("--rows", type=int, default=20000, help="records to land this run")
    ap.add_argument("--batches", type=int, default=5, help="landed files (= micro-batches) this run")
    ap.add_argument("--files-per-trigger", type=int, default=1)
    ap.add_argument("--scan-every", type=int, default=20, help="synthetic: 1 in N records is port-scan traffic")
    ap.add_argument("--dos-every", type=int, default=50, help="synthetic: 1 in N records is DoS traffic (0 = none)")
    ap.add_argument("--n-scanners", type=int, default=2)
    ap.add_argument("--n-normal", type=int, default=200)
    ap.add_argument("--background", choices=["real", "generated"], default="real",
                    help="synthetic: normal traffic drawn from real label-0 flows (default) or generated")
    ap.add_argument("--trigger", default="availableNow", help='availableNow (serverless) or an interval like "2 seconds" (classic)')
    ap.add_argument("--duration", type=int, default=60, help="seconds to run with an interval trigger")
    ap.add_argument("--no-verify", dest="verify", action="store_false", help="skip the check against PipelineModel")
    ap.add_argument("--reset", action="store_true", help="delete the landing folder and checkpoint first")
    ap.add_argument("--seed", type=int, default=config.SEED)
    args, unknown = ap.parse_known_args(argv)  # Databricks' Run button can pass kernel arguments; ignore them
    if unknown:
        print(f"[stream] ignoring arguments: {unknown}", file=sys.stderr)
    return vars(args)


if __name__ == "__main__":
    main(**_parse_args())
