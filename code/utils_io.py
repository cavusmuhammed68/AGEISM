"""Small I/O helpers: logging, key-results registry, figure and table writers."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import pandas as pd

import config

KEY_FILE = config.TAB_DIR / "key_results.json"


def get_logger(name: str) -> logging.Logger:
    config.ensure_dirs()
    log = logging.getLogger(name)
    if not log.handlers:
        log.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(name)s | %(message)s", "%H:%M:%S")
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        fh = logging.FileHandler(config.LOG_DIR / "pipeline.log", encoding="utf-8")
        fh.setFormatter(fmt)
        log.addHandler(sh)
        log.addHandler(fh)
    return log


def update_key_results(new: dict) -> dict:
    """Merge numbers used in the manuscript into results/tables/key_results.json."""
    config.ensure_dirs()
    data = json.loads(KEY_FILE.read_text(encoding="utf-8")) if KEY_FILE.exists() else {}
    data.update(new)
    KEY_FILE.write_text(json.dumps(data, indent=2, default=float), encoding="utf-8")
    return data


def read_key_results() -> dict:
    return json.loads(KEY_FILE.read_text(encoding="utf-8")) if KEY_FILE.exists() else {}


def cache_path(name: str) -> Path:
    config.ensure_dirs()
    return config.RESULTS_DIR / "cache" / name


class Budget:
    """Wall-clock guard so long jobs can stop cleanly and resume from the cache."""

    def __init__(self, seconds: float):
        self.t0, self.limit = time.time(), seconds

    def exhausted(self) -> bool:
        return time.time() - self.t0 > self.limit
