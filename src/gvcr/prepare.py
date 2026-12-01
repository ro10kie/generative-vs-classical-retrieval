"""Data preparation: Parquet event tables and the local validation split.

`prepare_data(cfg)` is what scripts/prepare_data.py and notebooks/m1_01 call.
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from gvcr.data import convert_jsonl, read_events
from gvcr.paths import Paths
from gvcr.provenance import code_digest
from gvcr.split import MS_PER_DAY, split_parquet

VALID_FILES = ("train", "valid_full", "valid_visible", "valid_labels")


def convert_if_missing(src: Path, dst: Path) -> str:
    if dst.exists():
        return f"exists: {dst}"
    if not src.exists():
        raise FileNotFoundError(f"{src} is missing; run scripts/download_data.sh first")
    n = convert_jsonl(src, dst)
    return f"converted {src} -> {dst}: {n:,} events"


def table_summary(path: Path) -> dict:
    """Counts and timestamp range of an event table."""
    return (
        read_events(path)
        .select(
            events=pl.len(),
            sessions=pl.col("session").n_unique(),
            items=pl.col("aid").n_unique(),
            min_ts=pl.col("ts").min(),
            max_ts=pl.col("ts").max(),
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )


def check_milliseconds(name: str, summary: dict) -> None:
    """The split and the co-visitation code assume millisecond timestamps."""
    if summary["max_ts"] < 10**12:
        raise ValueError(f"{name}: timestamps look like seconds, not milliseconds: {summary}")


def item_zero_next_clicks(valid_dir: Path) -> int:
    """Validation sessions whose first click after the cut is item 0 (decision 4.2-a)."""
    full = pl.scan_parquet(valid_dir / "valid_full.parquet")
    cuts = (
        pl.scan_parquet(valid_dir / "valid_visible.parquet").group_by("session").agg(cut=pl.len())
    )
    first_later_click = (
        full.join(cuts, on="session")
        .filter((pl.col("pos") >= pl.col("cut")) & (pl.col("type") == 0))
        .group_by("session")
        .agg(pl.col("aid").sort_by("pos").first())
    )
    return first_later_click.filter(pl.col("aid") == 0).select(pl.len()).collect().item()


def prepare_data(cfg: dict) -> dict:
    """Convert the downloaded files (if not done yet), check them, and build the validation
    split (if not built yet with the same parameters). Returns and writes stats.json.

    The full test week is converted here but not read: only its counts are taken, which
    `table_summary` computes without looking at labels.
    """
    p = Paths.from_config(cfg)
    days, seed = int(cfg["split"]["days"]), int(cfg["split"]["seed"])
    for src, dst in (
        (p.raw_train, p.train),
        (p.raw_kaggle_test, p.kaggle_test),
        (p.raw_test_full, p.test_full),
    ):
        print(convert_if_missing(src, dst))

    stats = {
        "train": table_summary(p.train),
        "kaggle_test": table_summary(p.kaggle_test),
        "test_full": table_summary(p.test_full),
    }
    for name, summary in stats.items():
        check_milliseconds(name, summary)

    # The split is rebuilt when its parameters or the code that makes it change.
    split_code = code_digest("data", "split", "labels")
    prev = (json.loads(p.stats.read_text()) if p.stats.exists() else {}).get("validation", {})
    same_split = (prev.get("days"), prev.get("seed"), prev.get("code_digest")) == (
        days,
        seed,
        split_code,
    )
    if same_split and all((p.valid / f"{f}.parquet").exists() for f in VALID_FILES):
        stats["validation"] = prev
        print(f"exists: {p.valid} (days={days}, seed={seed}, code {split_code})")
    else:
        stats["validation"] = split_parquet(
            p.train, p.valid, days=days, seed=seed, day_length=MS_PER_DAY
        )
        stats["validation"].update(days=days, seed=seed, code_digest=split_code)
        stats["validation"]["item_zero_next_clicks"] = item_zero_next_clicks(p.valid)
    p.stats.parent.mkdir(parents=True, exist_ok=True)
    p.stats.write_text(json.dumps(stats, indent=2) + "\n")
    return stats
