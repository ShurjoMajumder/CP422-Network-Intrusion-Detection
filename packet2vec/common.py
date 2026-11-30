"""Shared helpers (port of common.py; fixes the missing `import re`)."""
from __future__ import annotations

import os
import re
import time
from contextlib import ContextDecorator
from pathlib import Path


class timer(ContextDecorator):
    """Prints how long a block took."""

    def __init__(self, label: str):
        self.label = label

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        print(f"[timer] {self.label}: {time.perf_counter() - self.start:.1f}s", flush=True)
        return False


def natural_keys(text: str):
    """Sort key so that 2.pcap sorts before 10.pcap."""
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", str(text))]


def check_path(path) -> Path:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p} does not exist")
    return p


def sorted_files(directory, prefix: str = "", suffix: str = "") -> list[Path]:
    """Files in a directory with the given prefix/suffix, in natural order."""
    d = check_path(directory)
    files = [p for p in d.iterdir() if p.is_file() and p.name.startswith(prefix) and p.name.endswith(suffix)]
    return sorted(files, key=lambda p: natural_keys(p.name))


def copy_tree(src, dest) -> None:
    """Copies a directory tree file by file, without file metadata (permissions, times), which Databricks
    /Volumes paths may not support (shutil.copytree / copy2 copy metadata and can fail there)."""
    import shutil

    src, dest = Path(src), Path(dest)
    for root, _, files in os.walk(src):
        target = dest / Path(root).relative_to(src)
        target.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copyfile(Path(root) / f, target / f)


def _dbutils():
    try:
        from databricks.sdk.runtime import dbutils  # available on Databricks compute

        return dbutils
    except Exception:
        return None


def remove_path(path, missing_ok: bool = True) -> None:
    """Deletes a file or directory tree.

    Deleting through the /Volumes mount can fail on Databricks (e.g. "[Errno 126] Required key not available" for
    files an earlier session wrote), so on failure this retries with Databricks' file API (dbutils.fs.rm).
    """
    import shutil

    p = Path(path)
    if not p.exists() and not p.is_symlink():
        if missing_ok:
            return
        raise FileNotFoundError(p)
    try:
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        else:
            p.unlink()
        return
    except OSError as e:
        dbu = _dbutils()
        if dbu is None:
            raise
        try:
            dbu.fs.rm(str(p).replace("\\", "/"), True)
        except Exception as e2:
            raise OSError(f"cannot delete {p}: {e}; dbutils.fs.rm also failed: {e2}. Delete it in the Catalog "
                          "Explorer, or use a different model_name / spark_dir.") from e2


def ensure_dir(path) -> Path:
    p = Path(path)
    os.makedirs(p, exist_ok=True)
    return p
