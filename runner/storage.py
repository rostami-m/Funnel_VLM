"""Local filesystem helpers for experiment results."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path


def _path(value: str | Path) -> Path:
    text = str(value)
    return Path(text[7:] if text.startswith("file://") else text)


def join(base: str, *parts: str) -> str:
    return str(_path(base).joinpath(*parts))


def exists(path: str) -> bool:
    return _path(path).exists()


def makedirs(path: str) -> None:
    _path(path).mkdir(parents=True, exist_ok=True)


def open_file(path: str, mode: str = "rb"):
    target = _path(path)
    if any(flag in mode for flag in "wax"):
        target.parent.mkdir(parents=True, exist_ok=True)
    return target.open(mode)


def read_text(path: str) -> str:
    with open_file(path, "rb") as handle:
        return handle.read().decode("utf-8")


def write_text(path: str, text: str) -> None:
    with open_file(path, "wb") as handle:
        handle.write(text.encode("utf-8"))


def append_jsonl(path: str, record: dict) -> None:
    with open_file(path, "a") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def read_jsonl(path: str) -> list[dict]:
    if not exists(path):
        return []
    return [json.loads(line) for line in read_text(path).splitlines() if line.strip()]


def listdir(path: str, suffix: str = "") -> list[str]:
    base = _path(path)
    if not base.is_dir():
        return []
    return [str(item) for item in sorted(base.iterdir()) if item.name.endswith(suffix)]


def get(src_path: str, dst_path: str | Path) -> Path:
    source = _path(src_path)
    destination = Path(dst_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != destination.resolve():
        (shutil.copytree if source.is_dir() else shutil.copy2)(source, destination)
    return destination


def put(src_path: str | Path, dst_path: str) -> str:
    source = Path(src_path)
    destination = _path(dst_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != destination.resolve():
        if source.is_dir():
            shutil.copytree(source, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(source, destination)
    return str(destination)


def results_dir() -> str:
    return os.environ.get("RESULTS_DIR", "./results")


def check(path: str) -> int:
    probe = _path(join(path, ".storage_check"))
    try:
        makedirs(path)
        write_text(str(probe), "ok\n")
        if read_text(str(probe)).strip() != "ok":
            print(f"FAIL {path}: storage round-trip failed", file=sys.stderr)
            return 1
        probe.unlink()
    except OSError as exc:
        print(f"FAIL {path}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"OK   {path} (local, readable and writable)")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", metavar="PATH", default=None)
    arguments = parser.parse_args()
    raise SystemExit(check(arguments.check or results_dir()))
