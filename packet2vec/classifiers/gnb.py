"""Gaussian naive Bayes on Spark DataFrames without higher-order functions.

MLlib's NaiveBayes(modelType="gaussian") fails on Databricks Unity Catalog serverless ("Spark higher-order
functions are not supported in Unity Catalog"). This version fits with plain SQL aggregates (per-class mean and
population variance of each feature) and scores with ordinary column arithmetic, and can also score numpy arrays
locally (streaming). Same model as scikit-learn's GaussianNB, including its var_smoothing.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

MODEL_TYPE = "P2VGaussianNBModel"


class GaussianNB:
    def __init__(self, featuresCol: str = "features", labelCol: str = "label", var_smoothing: float = 1e-9):
        self.featuresCol = featuresCol
        self.labelCol = labelCol
        self.var_smoothing = float(var_smoothing)

    def fit(self, df, dim: int) -> "GaussianNBModel":
        from pyspark.ml.functions import vector_to_array
        from pyspark.sql import functions as F

        arr = vector_to_array(F.col(self.featuresCol))
        aggs = [F.count("*").alias("n")]
        aggs += [F.avg(arr[i]).alias(f"m{i}") for i in range(dim)]
        aggs += [F.var_pop(arr[i]).alias(f"v{i}") for i in range(dim)]
        rows = df.groupBy(F.col(self.labelCol).cast("int").alias("y")).agg(*aggs).collect()
        if {int(r["y"]) for r in rows} != {0, 1}:
            raise RuntimeError("Gaussian naive Bayes needs both benign and malicious training packets")
        rows = sorted(rows, key=lambda r: int(r["y"]))
        counts = np.array([r["n"] for r in rows], dtype=np.float64)
        means = np.array([[r[f"m{i}"] or 0.0 for i in range(dim)] for r in rows], dtype=np.float64)
        var = np.array([[r[f"v{i}"] or 0.0 for i in range(dim)] for r in rows], dtype=np.float64)
        var += self.var_smoothing * max(float(var.max()), 1e-12)
        return GaussianNBModel(np.log(counts / counts.sum()), means, var, self.featuresCol)


class GaussianNBModel:
    def __init__(self, log_prior: np.ndarray, means: np.ndarray, var: np.ndarray, featuresCol: str = "features"):
        self.log_prior = np.asarray(log_prior, dtype=np.float64)
        self.means = np.asarray(means, dtype=np.float64)
        self.var = np.asarray(var, dtype=np.float64)
        self.featuresCol = featuresCol

    @property
    def dim(self) -> int:
        return self.means.shape[1]

    def _constant(self, c: int) -> float:
        return float(self.log_prior[c] - 0.5 * np.sum(np.log(2 * math.pi * self.var[c])))

    def transform(self, df):
        """Adds `probability` (vector [P(benign), P(malicious)]) and `prediction`, like an MLlib model."""
        from pyspark.ml.functions import array_to_vector, vector_to_array
        from pyspark.sql import functions as F

        arr = vector_to_array(F.col(self.featuresCol))
        ll = []
        for c in (0, 1):
            terms = [(arr[i] - float(self.means[c, i])) * (arr[i] - float(self.means[c, i]))
                     * float(-0.5 / self.var[c, i]) for i in range(self.dim)]
            total = terms[0]
            for t in terms[1:]:
                total = total + t
            ll.append(total + F.lit(self._constant(c)))
        diff = ll[0] - ll[1]  # log P(benign|x) - log P(malicious|x), up to the shared normaliser
        p1 = F.when(diff > 700, F.lit(0.0)).when(diff < -700, F.lit(1.0)).otherwise(1.0 / (1.0 + F.exp(diff)))
        return (df.withColumn("_p1", p1)
                .withColumn("probability", array_to_vector(F.array(1.0 - F.col("_p1"), F.col("_p1"))))
                .withColumn("prediction", (F.col("_p1") >= 0.5).cast("double"))
                .drop("_p1"))

    def predict_proba_numpy(self, x: np.ndarray) -> np.ndarray:
        """P(malicious) for rows of x, computed locally."""
        x = np.asarray(x, dtype=np.float64)
        ll = np.stack([-0.5 * (((x - self.means[c]) ** 2) / self.var[c]).sum(axis=1) + self._constant(c)
                       for c in (0, 1)], axis=1)
        d = np.clip(ll[:, 0] - ll[:, 1], -700, 700)
        return 1.0 / (1.0 + np.exp(d))

    def to_json(self) -> str:
        return json.dumps({"type": MODEL_TYPE, "featuresCol": self.featuresCol, "log_prior": self.log_prior.tolist(),
                           "means": self.means.tolist(), "var": self.var.tolist()})

    @staticmethod
    def from_json(text: str) -> "GaussianNBModel":
        d = json.loads(text)
        return GaussianNBModel(np.array(d["log_prior"]), np.array(d["means"]), np.array(d["var"]), d["featuresCol"])

    def save(self, path) -> None:
        """Saved through Spark (one-line text file), like the MLlib models, so it can live next to them on a volume."""
        from packet2vec.spark import get_spark

        get_spark().createDataFrame([(self.to_json(),)], ["value"]).coalesce(1).write.mode("overwrite").text(
            str(path).replace("\\", "/"))

    @staticmethod
    def load(path) -> "GaussianNBModel":
        from packet2vec.spark import get_spark

        rows = get_spark().read.text(str(path).replace("\\", "/")).collect()
        if not rows:
            raise FileNotFoundError(f"no Gaussian NB model at {path}")
        return GaussianNBModel.from_json(rows[0]["value"])
