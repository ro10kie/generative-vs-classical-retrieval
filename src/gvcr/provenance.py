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
        # Untracked files count too: a new module that is not committed yet changes results.
        ["git", "status", "--porcelain", "--", "src", "scripts", "configs"],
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


def code_digest(*modules: str) -> str:
    """Digest of gvcr source modules, for cache keys: a code change invalidates the cache."""
    package = Path(__file__).parent
    h = hashlib.sha256()
    for name in modules:
        h.update((package / f"{name}.py").read_bytes())
    return h.hexdigest()[:16]


def current_git(cfg: dict) -> dict[str, Any]:
    """The caller's git state; a remote container (no git) receives it in cfg["_git"]."""
    return cfg.get("_git") or git_state()


def provenance(cfg: dict, seed: int | None) -> dict[str, Any]:
    return {
        **current_git(cfg),
        # When this record is written, which is after the run (records written before 2026-12-07
        # name it started_at); a run's own length is in its seconds_this_run, where it has one.
        "written_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "seed": seed,
        "config_source": cfg.get("_source"),
        "smoke": cfg.get("smoke", False),
        "environment": environment(),
    }


def write_result(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False, default=str) + "\n")
    return path
