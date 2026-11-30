"""Exclusive artifact publication within an existing experiment."""
import json
import os
import tempfile
from pathlib import Path

def publish(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(descriptor)
    try:
        writer(temporary)
        os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)

def write_json(path, value):
    publish(path, lambda temporary: Path(temporary).write_text(
        json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"))
