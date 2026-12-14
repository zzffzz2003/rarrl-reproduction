"""Small, durable experiment outputs."""

import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def provenance(config):
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                         stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    blob = json.dumps(config, sort_keys=True).encode()
    return {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
            "commit": commit, "config_sha256": hashlib.sha256(blob).hexdigest()}


def create_run(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path
