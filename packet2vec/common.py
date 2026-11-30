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


# Databricks /Volumes notes. Python's view of a volume through the /Volumes mount cannot always touch paths that
# Spark (or an earlier session) created there: even os.stat can fail with "[Errno 126] Required key not available".
# Files Python itself writes and later reads back are fine. So code here never walks Spark-written folders through
# the mount: existence checks, deletes and folder copies fall back to Databricks' file API (dbutils.fs).


def _dbutils():
    try:
        from databricks.sdk.runtime import dbutils  # available on Databricks compute

        return dbutils
    except Exception:
        return None


def _db_path(p) -> str:
    return str(p).replace("\\", "/")


def path_exists(path) -> bool:
    """Path.exists(), falling back to dbutils.fs.ls where the mount refuses to look."""
    p = Path(path)
    try:
        return p.exists() or p.is_symlink()
    except OSError:
        dbu = _dbutils()
        if dbu is None:
            raise
        try:
            dbu.fs.ls(_db_path(p))
            return True
        except Exception:
            return False


def remove_path(path, missing_ok: bool = True) -> None:
    """Deletes a file or directory tree, retrying with dbutils.fs.rm when the mount refuses."""
    import shutil

    p = Path(path)
    try:
        if not p.exists() and not p.is_symlink():
            if missing_ok:
                return
            raise FileNotFoundError(p)
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        else:
            p.unlink()
        return
    except FileNotFoundError:
        if missing_ok:
            return
        raise
    except OSError as e:
        dbu = _dbutils()
        if dbu is None:
            raise
        try:
            dbu.fs.rm(_db_path(p), True)
        except Exception as e2:
            if missing_ok and "not found" in str(e2).lower():
                return
            raise OSError(f"cannot delete {p}: {e}; dbutils.fs.rm also failed: {e2}. Delete it in the Catalog "
                          "Explorer, or use a different model_name / spark_dir.") from e2


def copy_tree(src, dest) -> None:
    """Copies a directory tree (e.g. a saved Spark model) to `dest`.

    On Databricks this uses dbutils.fs.cp, since Spark-written folders on a volume may not be readable through the
    mount. Elsewhere it copies file by file without metadata (shutil.copytree / copy2 also copy permissions).
    """
    import shutil

    dbu = _dbutils()
    if dbu is not None:
        dbu.fs.cp(_db_path(src), _db_path(dest), True)
        return
    src, dest = Path(src), Path(dest)
    if not src.is_dir():
        raise FileNotFoundError(src)
    for root, _, files in os.walk(src):
        target = dest / Path(root).relative_to(src)
        target.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copyfile(Path(root) / f, target / f)


def replace_file(src, dest) -> None:
    """Copies a local file to `dest` (e.g. on a volume), deleting any existing file there first."""
    import shutil

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    remove_path(dest)
    shutil.copyfile(src, dest)


def ensure_dir(path) -> Path:
    p = Path(path)
    os.makedirs(p, exist_ok=True)
    return p
