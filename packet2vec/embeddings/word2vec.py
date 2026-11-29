"""Skip-gram word2vec with NCE loss (port of embeddings/word2vec.py, TF1 graph via tf.compat.v1).

Same model as the original: embeddings ~ U(-1, 1), NCE weights ~ truncated normal (stddev 1/sqrt(D)), NCE with
`num_negative` sampled classes, plain gradient descent. The device pin to /gpu:0 is dropped so it runs on CPU.
`update_model` restores the previous checkpoint into a fresh graph instead of re-importing the meta graph.
"""
from __future__ import annotations

import math
import os
import random
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402

from packet2vec.embeddings.helpers import generate_batch, is_batch_good  # noqa: E402

tf1 = tf.compat.v1
tf1.disable_eager_execution()

CHECKPOINT_NAME = "embeddings_model"
MAX_BATCH_RETRIES = 1000


def _build_graph(vocab_size: int, embedding_size: int, num_negative: int, learning_rate: float, seed: int):
    graph = tf1.Graph()
    with graph.as_default():
        tf1.set_random_seed(seed)
        train_inputs = tf1.placeholder(tf.int32, shape=[None], name="train_inputs")
        train_labels = tf1.placeholder(tf.int32, shape=[None, 1], name="train_labels")
        embeddings = tf1.Variable(tf1.random_uniform([vocab_size, embedding_size], -1.0, 1.0), name="embeddings")
        embed = tf.nn.embedding_lookup(embeddings, train_inputs)
        nce_weights = tf1.Variable(
            tf1.truncated_normal([vocab_size, embedding_size], stddev=1.0 / math.sqrt(embedding_size)),
            name="nce_weights")
        nce_biases = tf1.Variable(tf1.zeros([vocab_size]), name="nce_biases")
        loss = tf.reduce_mean(
            tf.nn.nce_loss(weights=nce_weights, biases=nce_biases, labels=train_labels, inputs=embed,
                           num_sampled=num_negative, num_classes=vocab_size),
            name="loss")
        optimizer = tf1.train.GradientDescentOptimizer(learning_rate).minimize(loss)
        norm = tf.sqrt(tf.reduce_sum(tf.square(embeddings), 1, keepdims=True), name="norm")
        normalized = embeddings / norm
        saver = tf1.train.Saver()
        init = tf1.global_variables_initializer()
    return graph, dict(inputs=train_inputs, labels=train_labels, loss=loss, optimizer=optimizer,
                       normalized=normalized, saver=saver, init=init)


def train(int_tokens, save_dir, vocab_size: int, embedding_size: int = 128, batch_size: int = 128,
          num_skips: int = 2, skip_window: int = 1, num_negative: int = 64, num_steps: int = 100001,
          learning_rate: float = 1.0, restore_dir=None, seed: int = 42, log_every: int = 2000) -> np.ndarray:
    """Trains on one token sequence, optionally continuing from `restore_dir`. Returns normalised embeddings."""
    random.seed(seed)
    graph, t = _build_graph(vocab_size, embedding_size, num_negative, learning_rate, seed)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    with tf1.Session(graph=graph) as session:
        if restore_dir is not None:
            ckpt = tf1.train.latest_checkpoint(str(restore_dir))
            if ckpt is None:
                raise FileNotFoundError(f"no embeddings checkpoint in {restore_dir}")
            t["saver"].restore(session, ckpt)
        else:
            session.run(t["init"])
        data_index = 0
        average_loss = 0.0
        for step in range(num_steps):
            for _ in range(MAX_BATCH_RETRIES):
                batch, labels, data_index = generate_batch(int_tokens, data_index, batch_size, num_skips, skip_window)
                if is_batch_good(batch):
                    break
            _, loss = session.run([t["optimizer"], t["loss"]], feed_dict={t["inputs"]: batch, t["labels"]: labels})
            average_loss += loss
            if log_every and step % log_every == 0:
                if step > 0:
                    average_loss /= log_every
                print(f"[word2vec] step {step}: average loss {average_loss:.4f}", flush=True)
                average_loss = 0.0
        t["saver"].save(session, str(save_dir / CHECKPOINT_NAME))
        return session.run(t["normalized"])


def new_model(int_tokens, save_dir, vocab_size: int, **hyper) -> np.ndarray:
    return train(int_tokens, save_dir, vocab_size, restore_dir=None, **hyper)


def update_model(int_tokens, save_dir, vocab_size: int, load_dir, **hyper) -> np.ndarray:
    return train(int_tokens, save_dir, vocab_size, restore_dir=load_dir, **hyper)
