"""Classifier phase (paper Algorithm 5) with Spark MLlib, trained on all training packets in one pass.

  rfc  RandomForestClassifier           (the original grew 10 trees per file with warm_start)
  gnb  Gaussian naive Bayes (classifiers/gnb.py; MLlib's gaussian NaiveBayes fails on Unity Catalog serverless)
  lr   LogisticRegression
  mlp  MultilayerPerceptronClassifier   (hidden_layers sets the hidden sizes; input and output are added)

Models are saved to <spark_dir>/models/classifiers/<name>.
"""
from __future__ import annotations

from packet2vec.config import spark_path

NAMES = ("rfc", "gnb", "lr", "mlp")


def model_path(cfg: dict, name: str) -> str:
    return spark_path(cfg, "models", "classifiers", name)


def build(name: str, params: dict, dim: int, seed: int, weighted: bool):
    from pyspark.ml import classification as c

    params = dict(params or {})
    common = {"featuresCol": "features", "labelCol": "label"}
    if name == "rfc":
        est = c.RandomForestClassifier(seed=seed, **common, **params)
    elif name == "gnb":
        from packet2vec.classifiers.gnb import GaussianNB

        return GaussianNB(**common, **params)  # no class weights; the class priors come from the data
    elif name == "lr":
        est = c.LogisticRegression(**common, **params)
    elif name == "mlp":
        hidden = [int(x) for x in params.pop("hidden_layers", [64])]
        est = c.MultilayerPerceptronClassifier(layers=[dim, *hidden, 2], seed=seed, **common, **params)
    else:
        raise ValueError(f"unknown classifier {name!r} (use {', '.join(NAMES)})")
    if weighted:
        if name == "mlp":
            print("[classifiers] mlp does not support class weights; training it unweighted", flush=True)
        else:
            est.setWeightCol("weight")
    return est


def training_data(cfg: dict):
    """Training features with a double label and, for class_weight: balanced, a `weight` column."""
    from pyspark.sql import functions as F

    from packet2vec.pcaps import features

    df = features.read(cfg, "train").withColumn("label", F.col("label").cast("double"))
    if str(cfg.get("class_weight", "none")).lower() == "balanced":
        counts = {r["label"]: r["count"] for r in df.groupBy("label").count().collect()}
        n = sum(counts.values())
        w = {k: n / (len(counts) * v) for k, v in counts.items()}
        df = df.withColumn("weight", F.when(F.col("label") == 1.0, F.lit(w.get(1.0, 1.0)))
                           .otherwise(F.lit(w.get(0.0, 1.0))))
    return df


def train(cfg: dict, name: str):
    df = training_data(cfg)
    if df.where("label = 1.0").limit(1).count() == 0:
        raise RuntimeError("no malicious packets in the training set; cannot train a classifier")
    dim = int(cfg["hyper"]["embedding_size"])
    est = build(name, cfg.get("classifier_params", {}).get(name, {}), dim, int(cfg["hyper"]["seed"]),
                "weight" in df.columns)
    from packet2vec.classifiers.gnb import GaussianNB

    if isinstance(est, GaussianNB):
        model = est.fit(df, dim)
        model.save(model_path(cfg, name))
    else:
        model = est.fit(df)
        model.write().overwrite().save(model_path(cfg, name))
    print(f"[classifiers] trained {name} ({type(model).__name__})", flush=True)
    return model


MODEL_CLASSES = {
    "RandomForestClassificationModel": "RandomForestClassificationModel",
    "NaiveBayesModel": "NaiveBayesModel",
    "LogisticRegressionModel": "LogisticRegressionModel",
    "MultilayerPerceptronClassificationModel": "MultilayerPerceptronClassificationModel",
}


def load_model(path: str, class_name: str):
    from packet2vec.classifiers import gnb

    if class_name == gnb.MODEL_TYPE or class_name == "GaussianNBModel":
        return gnb.GaussianNBModel.load(path)
    from pyspark.ml import classification as c

    if class_name not in MODEL_CLASSES:
        raise ValueError(f"unsupported model type {class_name}")
    return getattr(c, class_name).load(path)
