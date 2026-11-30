"""Streaming mode: classify packets as they arrive, using a pre-trained model bundle.

Sources: stdin (a capture tool writing pcap to stdout), a watched folder of pcap files, or a replay of existing pcaps.
Flagged packets are grouped per flow (directional 5-tuple) per time window, and each group becomes one alert.
"""
from __future__ import annotations

import datetime as dt
import glob
import shutil
import time
from pathlib import Path

import numpy as np

from packet2vec import parallelpcap as pp
from packet2vec.classifiers.test import SparkScorer
from packet2vec.common import natural_keys
from packet2vec.model_bundle import Bundle

PROTO_NAMES = {1: "icmp", 6: "tcp", 17: "udp"}


def _iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class FlowAggregator:
    """Groups flagged packets by (window, proto, src, sport, dst, dport) and emits each window once it has passed."""

    def __init__(self, window_seconds: float, model_name: str):
        self.window = float(window_seconds)
        self.model = model_name
        self.groups: dict[tuple, list] = {}

    def add(self, b: pp.StreamBatch, flagged: np.ndarray, s: np.ndarray) -> None:
        for i in np.flatnonzero(flagged):
            ts = float(b.ts[i])
            w0 = np.floor(ts / self.window) * self.window
            key = (w0, int(b.proto[i]), int(b.src_ip[i]), int(b.src_port[i]), int(b.dst_ip[i]), int(b.dst_port[i]))
            g = self.groups.get(key)
            lab = int(b.labels[i]) if b.labels is not None else 0
            if g is None:
                self.groups[key] = [1, float(s[i]), float(s[i]), ts, ts, lab]
            else:
                g[0] += 1
                g[1] = max(g[1], float(s[i]))
                g[2] += float(s[i])
                g[3] = min(g[3], ts)
                g[4] = max(g[4], ts)
                g[5] += lab

    def flush(self, watermark: float | None = None) -> list[dict]:
        """Alerts for windows that ended before `watermark` minus one window of slack (all, if None)."""
        out = []
        for key in list(self.groups):
            w0 = key[0]
            if watermark is None or w0 + 2 * self.window <= watermark:
                n, mx, total, first, last, lab = self.groups.pop(key)
                out.append({
                    "window_start": _iso(w0), "window_end": _iso(w0 + self.window),
                    "srcip": pp.ip_to_str(key[2]), "sport": key[3], "dstip": pp.ip_to_str(key[4]), "dport": key[5],
                    "proto": PROTO_NAMES.get(key[1], str(key[1])), "n_packets": n, "max_score": mx,
                    "mean_score": total / n, "first_seen": _iso(first), "last_seen": _iso(last),
                    "model_name": self.model, "n_labelled_malicious": lab,
                })
        return sorted(out, key=lambda a: (a["window_start"], -a["max_score"]))


class Stats:
    def __init__(self, evaluate: bool):
        self.evaluate = evaluate
        self.start = time.perf_counter()
        self.packets = self.flagged = self.alerts = 0
        self.batches = 0
        self.batch_seconds = 0.0
        self.tp = self.fp = self.fn = self.tn = 0

    def update(self, b: pp.StreamBatch, flagged: np.ndarray, seconds: float) -> None:
        self.packets += b.size
        self.flagged += int(flagged.sum())
        self.batches += 1
        self.batch_seconds += seconds
        if self.evaluate and b.labels is not None:
            y = b.labels == 1
            self.tp += int((flagged & y).sum())
            self.fp += int((flagged & ~y).sum())
            self.fn += int((~flagged & y).sum())
            self.tn += int((~flagged & ~y).sum())

    def line(self) -> str:
        el = max(time.perf_counter() - self.start, 1e-9)
        s = (f"[stream] {self.packets} packets ({self.packets / el:.0f}/s), {self.flagged} flagged, "
             f"{self.alerts} alerts, {1000 * self.batch_seconds / max(self.batches, 1):.1f} ms/batch")
        if self.evaluate:
            p = self.tp / max(self.tp + self.fp, 1)
            r = self.tp / max(self.tp + self.fn, 1)
            s += f" | precision {p:.3f} recall {r:.3f} (TP {self.tp} FP {self.fp} FN {self.fn} TN {self.tn})"
        return s


def _replay_files(pattern: str) -> list[Path]:
    p = Path(pattern)
    files = sorted(p.iterdir()) if p.is_dir() else [Path(x) for x in glob.glob(pattern)]
    return sorted([f for f in files if f.is_file()], key=lambda f: natural_keys(f.name))


def _watch_files(folder: Path, idle_exit: float | None, poll: float = 1.0):
    """Yields pcap files in `folder` once they have stopped growing; finished files go to folder/processed/."""
    sizes: dict[Path, int] = {}
    idle_since = time.monotonic()
    done_dir = folder / "processed"
    while True:
        ready = []
        for f in sorted(folder.iterdir(), key=lambda f: natural_keys(f.name)):
            if not f.is_file() or f.name.startswith("."):
                continue
            size = f.stat().st_size
            if sizes.get(f) == size and size > 0:
                ready.append(f)
            sizes[f] = size
        for f in ready:
            sizes.pop(f, None)
            yield f
            done_dir.mkdir(exist_ok=True)
            shutil.move(str(f), done_dir / f.name)
            idle_since = time.monotonic()
        if idle_exit is not None and time.monotonic() - idle_since > idle_exit:
            return
        time.sleep(poll)


def run(bundle: Bundle, stream_cfg: dict, sinks: list, *, stdin: bool = False, watch: str | None = None,
        replay: str | None = None, realtime: bool = False, speed: float = 1.0, labels: dict | None = None,
        idle_exit: float | None = None) -> Stats:
    if sum(bool(x) for x in (stdin, watch, replay)) != 1:
        raise ValueError("choose exactly one of --stdin, --watch DIR, --replay PATTERN")
    sf = pp.StreamFeaturizer(str(bundle.dict_path), bundle.embeddings, bundle.ngram)
    scores = SparkScorer(bundle.classifier)
    if labels:
        sf.set_labeler(labels)
    agg = FlowAggregator(stream_cfg["window_seconds"], bundle.name)
    stats = Stats(evaluate=bool(labels))
    status_every = float(stream_cfg.get("status_seconds", 10))
    last_status = time.perf_counter()
    print(f"[stream] model {bundle.name} ({bundle.classifier_name}), threshold {bundle.threshold:.4g}, "
          f"ngram {bundle.ngram}, vocab {bundle.manifest['vocab_size']}", flush=True)

    def emit(alerts):
        if alerts:
            stats.alerts += len(alerts)
            for s in sinks:
                s.write(alerts)

    def sources():
        if stdin:
            yield None
        elif replay:
            files = _replay_files(replay)
            if not files:
                raise FileNotFoundError(f"no files match {replay}")
            yield from files
        else:
            yield from _watch_files(Path(watch), idle_exit)

    replay_clock = None  # (first packet ts, wall time) for --realtime

    def consume():
        nonlocal replay_clock, last_status
        while True:
            b = sf.next_batch(stream_cfg["batch_packets"], stream_cfg["batch_millis"])
            if b.size:
                if realtime and replay:
                    if replay_clock is None:
                        replay_clock = (float(b.ts[0]), time.monotonic())
                    due = replay_clock[1] + (float(b.ts[0]) - replay_clock[0]) / speed
                    delay = due - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                t0 = time.perf_counter()
                s = scores(b.features)
                flagged = s >= bundle.threshold
                agg.add(b, flagged, s)
                stats.update(b, flagged, time.perf_counter() - t0)
                emit(agg.flush(float(b.ts.max())))
            if time.perf_counter() - last_status >= status_every:
                print(stats.line(), flush=True)
                last_status = time.perf_counter()
            if b.eof:
                return

    try:
        for src in sources():
            if src is None:
                sf.open_stdin()
                print("[stream] reading pcap from stdin", flush=True)
                consume()
                continue
            try:
                sf.open_file(str(src))
                print(f"[stream] reading {src}", flush=True)
                consume()
            except Exception as e:  # a bad file must not stop a long-running stream
                print(f"[stream] skipping {src}: {e}", flush=True)
    except KeyboardInterrupt:
        print("[stream] interrupted", flush=True)
    finally:
        emit(agg.flush(None))
        sf.close()
        for s in sinks:
            s.close()
        print(stats.line(), flush=True)
    return stats
