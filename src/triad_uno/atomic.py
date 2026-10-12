"""Durable atomic JSON replacement, including bounded Windows sharing retries."""
import json
import logging
import os
from pathlib import Path
import tempfile
import time

_WINDOWS = os.name == "nt"


def _replace_with_retry(source, destination):
    for attempt in range(11):
        try:
            os.replace(source, destination)
            return
        except PermissionError as exc:
            if not _WINDOWS or getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 10:
                raise
            if attempt == 0:
                logging.getLogger(__name__).warning("Retrying transient Windows atomic replacement: %s", destination)
            time.sleep(min(.01 * 2**attempt, .1))


def atomic_write_json(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
    fd, name = tempfile.mkstemp(prefix="." + destination.name + ".tmp-", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        _replace_with_retry(name, destination)
        if os.name == "posix":
            directory = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        Path(name).unlink(missing_ok=True)
