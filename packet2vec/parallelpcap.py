"""Python bridge to the Java ParallelPcap library (replaces the Boost.Python module `parallelpcap`).

The JVM is started on first use, with the jar from $PARALLELPCAP_JAR or java/parallelpcap/target/parallelpcap.jar.
Heap size comes from $P2V_JVM_XMX (default 4g). Large arrays cross as Java primitive arrays, which numpy reads
through the buffer protocol.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
_DEFAULT_JAR = _REPO / "java" / "parallelpcap" / "target" / "parallelpcap.jar"
_pkg = None


def jar_path() -> Path:
    return Path(os.environ.get("PARALLELPCAP_JAR", _DEFAULT_JAR))


def _java():
    """Starts the JVM if needed and returns the Java package ca.cp422.parallelpcap."""
    global _pkg
    if _pkg is not None:
        return _pkg
    import jpype

    if not jpype.isJVMStarted():
        jar = jar_path()
        if not jar.exists():
            raise FileNotFoundError(
                f"{jar} not found. Build it with `mvn -f java/parallelpcap/pom.xml package` "
                "or set PARALLELPCAP_JAR."
            )
        jpype.startJVM(f"-Xmx{os.environ.get('P2V_JVM_XMX', '4g')}", classpath=[str(jar)], convertStrings=True)
    _pkg = jpype.JPackage("ca").cp422.parallelpcap
    return _pkg


def _jints(values) -> "object":
    import jpype

    return jpype.JArray(jpype.JInt)([int(v) for v in values])


def _jfloats(arr: np.ndarray) -> "object":
    import jpype

    return jpype.JArray(jpype.JFloat)(np.ascontiguousarray(arr, dtype=np.float32).ravel())


def _np(jarr, dtype) -> np.ndarray:
    return np.array(jarr, dtype=dtype, copy=True)


def setParallelPcapThreads(n: int) -> None:
    _java().Parallel.setThreads(int(n))


def ReadPcap(input_dir: str, ngrams: list[int], vocab_size: int, output_dir: str, debug: bool = False) -> None:
    """Tokens phase (Algorithms 1 and 2). Writes dict/, intVector/, intVectorVector/ and pcaps/ under output_dir."""
    _java().ReadPcap(str(input_dir), _jints(ngrams), int(vocab_size), str(output_dir), bool(debug)).run()


def buildDictionary(input_dir: str, ngrams: list[int], vocab_size: int, dict_path: str, debug: bool = False) -> None:
    """Pass 1 only: counts n-grams over the pcaps in input_dir and saves the dictionary (no other files)."""
    _java().ReadPcap.buildDictionary(str(input_dir), _jints(ngrams), int(vocab_size), str(dict_path), bool(debug))


class TokenChunk:
    """Up to N tokenized packets from PacketTokenizer, as numpy arrays."""

    def __init__(self, jc):
        self.size = int(jc.getSize())
        self.first_index = int(jc.getFirstIndex())
        self.lengths = _np(jc.getLengths(), np.int32)
        self.ids = _np(jc.getIds(), np.int32)
        self.ts_sec = _np(jc.getTsSec(), np.int64)
        self.ts_usec = _np(jc.getTsUsec(), np.int64)
        self.src_ip = _np(jc.getSrcIp(), np.int64) & 0xFFFFFFFF
        self.dst_ip = _np(jc.getDstIp(), np.int64) & 0xFFFFFFFF
        self.src_port = _np(jc.getSrcPort(), np.int32)
        self.dst_port = _np(jc.getDstPort(), np.int32)
        self.proto = _np(jc.getProto(), np.int32)
        self.frame_len = _np(jc.getFrameLen(), np.int32)
        self.labels = _np(jc.getLabels(), np.int32)
        self.attack_codes = _np(jc.getAttackCodes(), np.int32)


class PacketTokenizer:
    """Tokenizes pcaps with a saved dictionary, in memory: open(pcap), then next_chunk(n) until chunk.size == 0."""

    def __init__(self, dict_path: str, labels: dict | None):
        kind, path = _labels(labels)
        self._j = _java().PacketTokenizer(str(dict_path), kind, path)

    def open(self, pcap_path: str) -> None:
        self._j.open(str(pcap_path))

    def next_chunk(self, max_packets: int) -> TokenChunk:
        return TokenChunk(self._j.nextChunk(int(max_packets)))

    def category_names(self) -> list[str]:
        return [str(s) for s in self._j.categoryNames()]

    def close(self) -> None:
        self._j.close()


def translateDirectory(dict_path: str, input_dir: str, output_dir: str, debug: bool = False) -> None:
    """Tokenizes the pcaps in input_dir with an existing dictionary (the test set): writes pcaps/, intVector/,
    intVectorVector/ and lengths/ under output_dir."""
    _java().ReadPcap.translateDirectory(str(dict_path), str(input_dir), str(output_dir), bool(debug))


def _labels(labels: dict | None) -> tuple[str, str]:
    labels = labels or {}
    return str(labels.get("kind") or "none"), str(labels.get("path") or "")


class Packet2Vec:
    """Features phase (Algorithm 4): mean embeddings per packet, and labels."""

    def __init__(self, embeddings: np.ndarray | None, labels: dict | None, debug: bool = False):
        kind, path = _labels(labels)
        j = _java()
        if embeddings is None:
            self._j = j.Packet2Vec(path, kind, bool(debug))
            self.dim = 0
        else:
            rows, self.dim = embeddings.shape
            self._j = j.Packet2Vec(_jfloats(embeddings), rows, self.dim, path, kind, bool(debug))

    def generateX(self, token_path: str) -> np.ndarray:
        return _np(self._j.generateX(str(token_path)), np.float32).reshape(-1, self.dim)

    def generateY(self, info_path: str) -> np.ndarray:
        return _np(self._j.generateY(str(info_path)), np.int32)

    def attacks(self, info_path: str) -> list[str]:
        return [str(s) for s in self._j.attacks(str(info_path))]

    def attackCodes(self, info_path: str, names: list[str]) -> np.ndarray:
        """Per-packet index into `names` (extended in place; 0 = "Normal")."""
        import jpype

        jnames = jpype.java.util.ArrayList()
        for n in names:
            jnames.add(n)
        codes = _np(self._j.attackCodes(str(info_path), jnames), np.int32)
        names[:] = [str(n) for n in jnames]
        return codes


class TestPcap:
    """Test phase: raw pcap -> features, plus labels from the last call."""

    def __init__(self, dict_path: str, embeddings: np.ndarray, ngrams: list[int], labels: dict | None,
                 debug: bool = False):
        kind, path = _labels(labels)
        rows, self.dim = embeddings.shape
        self._j = _java().TestPcap(str(dict_path), _jfloats(embeddings), rows, self.dim, _jints(ngrams), path, kind,
                                   bool(debug))

    def featureVector(self, pcap_path: str) -> np.ndarray:
        return _np(self._j.featureVector(str(pcap_path)), np.float32).reshape(-1, self.dim)

    def labelVector(self) -> np.ndarray:
        return _np(self._j.labelVector(), np.int32)

    def categoryVector(self) -> list[str]:
        return [str(s) for s in self._j.categoryVector()]


class StreamBatch:
    """One micro-batch from StreamFeaturizer, converted to numpy."""

    def __init__(self, jb, dim: int):
        self.size = int(jb.getSize())
        self.eof = bool(jb.isEof())
        self.features = _np(jb.getFeatures(), np.float32).reshape(-1, dim)
        self.ts = _np(jb.getTsSec(), np.int64) + _np(jb.getTsUsec(), np.int64) / 1e6
        self.src_ip = _np(jb.getSrcIp(), np.int64) & 0xFFFFFFFF
        self.dst_ip = _np(jb.getDstIp(), np.int64) & 0xFFFFFFFF
        self.src_port = _np(jb.getSrcPort(), np.int32)
        self.dst_port = _np(jb.getDstPort(), np.int32)
        self.proto = _np(jb.getProto(), np.int32)
        self.frame_len = _np(jb.getFrameLen(), np.int32)
        labels = jb.getLabels()
        self.labels = None if labels is None else _np(labels, np.int32)


class StreamFeaturizer:
    """Streaming featurizer: open a source, then call next_batch() until batch.eof."""

    def __init__(self, dict_path: str, embeddings: np.ndarray, ngrams: list[int]):
        rows, self.dim = embeddings.shape
        self._j = _java().StreamFeaturizer(str(dict_path), _jfloats(embeddings), rows, self.dim, _jints(ngrams))

    def set_labeler(self, labels: dict) -> None:
        kind, path = _labels(labels)
        self._j.setLabeler(kind, path)

    def open_stdin(self) -> None:
        self._j.openStdin()

    def open_file(self, path: str) -> None:
        self._j.openFile(str(path))

    def next_batch(self, max_packets: int, max_millis: int) -> StreamBatch:
        return StreamBatch(self._j.nextBatch(int(max_packets), int(max_millis)), self.dim)

    def close(self) -> None:
        self._j.close()


def ip_to_str(ip: int) -> str:
    ip = int(ip)
    return f"{ip >> 24 & 255}.{ip >> 16 & 255}.{ip >> 8 & 255}.{ip & 255}"
