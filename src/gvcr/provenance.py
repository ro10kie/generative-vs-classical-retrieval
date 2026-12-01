"""What a result file records about how it was produced."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl


def git_state() -> dict[str, Any]:
    """Current commit, and whether tracked code differs from it."""
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no", "--", "src", "scripts", "configs"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return {"commit": commit, "dirty": bool(dirty)}


def environment() -> dict[str, str]:
    return {
        "machine": f"{platform.machine()} {platform.system()} {platform.release()}",
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "polars": pl.__version__,
        "numpy": np.__version__,
    }


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def provenance(cfg: dict, seed: int | None) -> dict[str, Any]:
    return {
        **git_state(),
        "started_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "seed": seed,
        "config_source": cfg.get("_source"),
        "smoke": cfg.get("smoke", False),
        "environment": environment(),
    }


def write_result(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False, default=str) + "\n")
    return path
