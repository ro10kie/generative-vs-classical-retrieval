"""Kaggle submission files and late submissions (docs/design.md, section 4.5)."""

from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import polars as pl

from gvcr.data import TYPE_NAMES
from gvcr.heldout import log_use, require


def to_submission(pred: pl.DataFrame) -> pl.DataFrame:
    """Prediction frame -> the competition's `session_type,labels` rows."""
    return pl.concat(
        [
            pred.select(
                session_type=pl.col("session").cast(pl.String) + f"_{t}",
                labels=pl.col(t).cast(pl.List(pl.String)).list.join(" "),
            )
            for t in TYPE_NAMES
        ]
    )


def write_submission(pred: pl.DataFrame, path: Path, expected_sessions: int) -> Path:
    """Write a submission and check it covers every test session for every event type."""
    sub = to_submission(pred)
    if sub.height != 3 * expected_sessions or sub["session_type"].n_unique() != sub.height:
        raise ValueError(f"submission has {sub.height} rows, expected {3 * expected_sessions}")
    path.parent.mkdir(parents=True, exist_ok=True)
    sub.write_csv(path)
    return path


def _kaggle(*args: str) -> str:
    """Run the Kaggle CLI of this environment. Credentials stay outside the repository."""
    out = subprocess.run(
        [sys.executable, "-m", "kaggle", *args], capture_output=True, text=True, check=True
    )
    return out.stdout


def submit_to_kaggle(cfg: dict, path: Path, message: str, allow_heldout: bool = False) -> dict:
    """Late submission to the competition (at most 5 per day). Logged as held-out use.

    In smoke runs nothing is sent: the command is printed and the log entry is marked dry_run.
    """
    require(allow_heldout, "submit_to_kaggle")
    competition = cfg["kaggle"]["competition"]
    sidecar = Path(path).with_suffix(".json")
    record = {
        "file": Path(path).name,
        "message": message,
        "competition": competition,
        # How the file was made (commit, dirty, config), as opposed to when it was sent.
        "file_provenance": json.loads(sidecar.read_text()) if sidecar.exists() else None,
    }
    if cfg.get("smoke"):
        print(f"dry run: kaggle competitions submit -c {competition} -f {path} -m {message!r}")
        return log_use(cfg, "kaggle_submission", {**record, "dry_run": True})
    output = _kaggle("competitions", "submit", "-c", competition, "-f", str(path), "-m", message)
    return log_use(cfg, "kaggle_submission", {**record, "dry_run": False, "output": output.strip()})


def kaggle_scores(cfg: dict, n: int = 5) -> pl.DataFrame:
    """The n most recent submissions with their public and private scores."""
    text = _kaggle("competitions", "submissions", "-c", cfg["kaggle"]["competition"], "--csv")
    rows = list(csv.DictReader(io.StringIO(text)))
    return pl.DataFrame(rows).head(n) if rows else pl.DataFrame()
