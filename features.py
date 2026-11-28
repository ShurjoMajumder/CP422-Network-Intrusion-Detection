"""Feature engineering: derived columns + MLlib preprocessing Pipeline."""
from pyspark.ml import Pipeline
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import DataFrame, functions as F

# Heavy-tailed counts/rates -> log1p before scaling
LOG_FEATURES = [
    "sbytes", "dbytes", "spkts", "dpkts", "dur", "sload", "dload",
    "pkt_rate", "sintpkt", "dintpkt", "sjit", "djit", "sloss", "dloss",
]
LINEAR_FEATURES = ["sttl", "dttl", "smeansz", "dmeansz", "tcprtt"]
CAT_COLS = ["state", "service", "proto_grp"]


def add_features(df: DataFrame) -> DataFrame:
    """Adds pkt_rate (packets/s), proto_grp; log-transforms skewed columns in place; nulls -> 0."""
    df = (
        df.withColumn("proto_grp", F.when(F.col("proto").isin("tcp", "udp"), F.col("proto")).otherwise("other"))
        .withColumn("pkt_rate", (F.col("spkts") + F.col("dpkts")) / F.greatest(F.col("dur"), F.lit(1e-3)))
    )
    for c in LOG_FEATURES:
        df = df.withColumn(c, F.log1p(F.greatest(F.coalesce(F.col(c).cast("double"), F.lit(0.0)), F.lit(0.0))))
    for c in LINEAR_FEATURES:
        df = df.withColumn(c, F.coalesce(F.col(c).cast("double"), F.lit(0.0)))
    return df.fillna({"state": "-", "service": "-", "proto_grp": "other"})


def build_pipeline() -> Pipeline:
    idx_out = [f"{c}_idx" for c in CAT_COLS]
    ohe_out = [f"{c}_ohe" for c in CAT_COLS]
    return Pipeline(
        stages=[
            StringIndexer(inputCols=CAT_COLS, outputCols=idx_out, handleInvalid="keep"),
            OneHotEncoder(inputCols=idx_out, outputCols=ohe_out, dropLast=False, handleInvalid="keep"),
            VectorAssembler(inputCols=LOG_FEATURES + LINEAR_FEATURES + ohe_out, outputCol="raw_features"),
            StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True),
        ]
    )
