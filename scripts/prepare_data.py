"""Convert the downloaded OTTO files to Parquet and build the local validation split.

    uv run python scripts/prepare_data.py [--data-dir data] [--days 7] [--seed 42]

Inputs (scripts/download_data.sh):
    data/raw/otto-recsys-train.jsonl
    data/raw/competition/test.jsonl
    data/heldout/otto-recsys-test.jsonl

Outputs:
    data/processed/train.parquet          all training events
    data/processed/kaggle_test.parquet    truncated Kaggle test sessions (visible events only)
    data/heldout/test_full.parquet        full test week; read only for frozen configurations
    data/processed/valid/                 train.parquet, valid_full.parquet,
                                          valid_visible.parquet, valid_labels.parquet
    data/processed/stats.json             counts and checks printed below
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from gvcr.data import convert_jsonl, read_events
from gvcr.split import MS_PER_DAY, split_parquet


def ts_summary(path: Path) -> dict:
    lf = read_events(path)
    row = lf.select(
        events=pl.len(),
        sessions=pl.col("session").n_unique(),
        items=pl.col("aid").n_unique(),
        min_ts=pl.col("ts").min(),
        max_ts=pl.col("ts").max(),
        ts_not_whole_seconds=(pl.col("ts") % 1000 != 0).sum(),
    ).collect(engine="streaming")
    return row.row(0, named=True)


def convert_if_missing(src: Path, dst: Path) -> None:
    if dst.exists():
        print(f"exists: {dst}")
        return
    n = convert_jsonl(src, dst)
    print(f"converted {src} -> {dst}: {n:,} events")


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw, heldout = args.data_dir / "raw", args.data_dir / "heldout"
    processed = args.data_dir / "processed"
    files = {
        "train": (raw / "otto-recsys-train.jsonl", processed / "train.parquet"),
        "kaggle_test": (raw / "competition" / "test.jsonl", processed / "kaggle_test.parquet"),
        "test_full": (heldout / "otto-recsys-test.jsonl", heldout / "test_full.parquet"),
    }
    for src, dst in files.values():
        convert_if_missing(src, dst)

    stats: dict = {name: ts_summary(dst) for name, (_, dst) in files.items()}
    for name, s in stats.items():
        print(name, s)
    # The split assumes millisecond timestamps, as the organizers' testset.py does.
    for name, s in stats.items():
        if s["max_ts"] < 10**12:
            raise SystemExit(f"{name}: timestamps look like seconds, not milliseconds: {s}")

    valid_dir = processed / "valid"
    stats["validation"] = split_parquet(
        files["train"][1], valid_dir, days=args.days, seed=args.seed, day_length=MS_PER_DAY
    )
    stats["validation"]["days"] = args.days
    stats["validation"]["seed"] = args.seed
    stats["validation"]["item_zero_next_clicks"] = item_zero_next_clicks(valid_dir)
    print("validation", stats["validation"])
    (processed / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
