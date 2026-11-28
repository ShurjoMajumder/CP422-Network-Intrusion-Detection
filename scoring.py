"""Anomaly scoring: distance from a flow's feature vector to its assigned K-Means centroid."""
import json

from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession, functions as F


def add_scores(feat_df: DataFrame, kmeans_model, threshold: float) -> DataFrame:
    """Input has a `features` vector. Adds cluster, anomaly_score (Euclidean), is_anomaly.

    Distance is computed with JVM-side higher-order SQL functions (no Python UDF / Arrow needed).
    """
    centers = F.array(*[F.array(*[F.lit(float(x)) for x in c]) for c in kmeans_model.clusterCenters()])
    df = kmeans_model.transform(feat_df).withColumnRenamed("prediction", "cluster")
    sq = F.zip_with(
        vector_to_array("features"),
        F.element_at(centers, F.col("cluster") + 1),
        lambda a, b: (a - b) * (a - b),
    )
    dist = F.sqrt(F.aggregate(sq, F.lit(0.0), lambda acc, x: acc + x))
    return df.withColumn("anomaly_score", dist).withColumn("is_anomaly", F.col("anomaly_score") > F.lit(float(threshold)))


def save_json(spark: SparkSession, obj: dict, path: str) -> None:
    spark.createDataFrame([(json.dumps(obj),)], ["j"]).coalesce(1).write.mode("overwrite").text(path)


def load_json(spark: SparkSession, path: str) -> dict:
    return json.loads(spark.read.text(path).first()[0])
