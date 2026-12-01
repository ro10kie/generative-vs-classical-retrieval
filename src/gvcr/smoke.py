"""Smoke data: the same file layout as the real data, on about 1% of sessions.

Train and Kaggle-test sessions are sampled by a fixed hash of the session id. The held-out
file is a stand-in built from *training* sessions of another hash bucket, so smoke runs of the
held-out cells never read the real test week.
"""

from __future__ import annotations

import polars as pl

from gvcr.paths import Paths


def _bucket(buckets: int) -> pl.Expr:
    # A different multiplier from gvcr.split.dev_subsample's, so the smoke sample is not a subset
    # of the development subsample and smoke runs exercise dev filtering too.
    return ((pl.col("session").cast(pl.UInt64) * 2246822519) % (2**32)) % buckets


def make_smoke_data(smoke_cfg: dict, force: bool = False) -> dict[str, int]:
    """Write <smoke data_dir>/processed/{train,kaggle_test}.parquet and
    <smoke data_dir>/heldout/test_full.parquet from the real processed tables."""
    dst = Paths.from_config(smoke_cfg)
    src_cfg = {"paths": {"data_dir": smoke_cfg["smoke_data"]["source_data_dir"], "results_dir": ""}}
    src = Paths.from_config(src_cfg)
    buckets = int(smoke_cfg["smoke_data"]["session_buckets"])
    if dst.train.exists() and not force:
        return {"skipped": 1}
    counts = {}
    for name, source, target, bucket in (
        ("train", src.train, dst.train, 0),
        ("kaggle_test", src.kaggle_test, dst.kaggle_test, 0),
        ("test_full_stand_in", src.train, dst.test_full, 1),
    ):
        frame = pl.scan_parquet(source).filter(_bucket(buckets) == bucket).collect()
        target.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(target)
        counts[name] = frame.height
    return counts
