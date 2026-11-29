"""Skip-gram batching (port of embeddings/helpers.py)."""
from __future__ import annotations

import collections
import random

import numpy as np


def generate_batch(int_tokens, data_index: int, batch_size: int, num_skips: int, skip_window: int):
    """Standard word2vec skip-gram batch over one flat token sequence.

    Each centre word is paired with `num_skips` random context words within `skip_window`. Returns
    (batch [batch_size], labels [batch_size, 1], next data_index).
    """
    assert batch_size % num_skips == 0
    assert num_skips <= 2 * skip_window
    n = len(int_tokens)
    span = 2 * skip_window + 1
    if n < span:
        raise ValueError(f"token sequence of length {n} is shorter than the window span {span}")
    batch = np.empty(batch_size, dtype=np.int32)
    labels = np.empty((batch_size, 1), dtype=np.int32)
    buffer = collections.deque(maxlen=span)
    if data_index + span > n:
        data_index = 0
    buffer.extend(int(t) for t in int_tokens[data_index:data_index + span])
    data_index += span
    context = [w for w in range(span) if w != skip_window]
    for i in range(batch_size // num_skips):
        for j, c in enumerate(random.sample(context, num_skips)):
            batch[i * num_skips + j] = buffer[skip_window]
            labels[i * num_skips + j, 0] = buffer[c]
        if data_index == n:
            buffer.extend(int(t) for t in int_tokens[0:span])
            data_index = span
        else:
            buffer.append(int(int_tokens[data_index]))
            data_index += 1
    data_index = (data_index + n - span) % n
    return batch, labels, data_index


def is_batch_good(batch: np.ndarray) -> bool:
    """Rejects a batch whose most common token is half or more of the batch (as in the original)."""
    _, counts = np.unique(batch, return_counts=True)
    return counts.max() < len(batch) / 2
