"""Smoke data for milestone 2: the processed tables' layout on a small stand-in.

The stand-in holds the training-period rows of 1 in `user_buckets` users (a fixed hash of the
user index), split again into three periods at the smoke configuration's cut-offs, which lie
inside the training period. Smoke runs therefore never read the real validation or test periods.
Numbers from smoke runs are never reported.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from gvcr.m2.data import M2Paths, build_tables


def make_smoke_data(cfg: dict, force: bool = False) -> dict:
    """Write <smoke data_dir>/processed/<category>/ from the real processed tables."""
    if not cfg.get("smoke"):
        raise ValueError("make_smoke_data takes the smoke configuration")
    dst = M2Paths.from_config(cfg)
    src = M2Paths(Path(cfg["smoke_data"]["source_data_dir"]), Path(), dst.category)
    if dst.interactions.exists() and not force:
        _copy_image_vectors(src, dst)
        return json.loads(dst.conversion.read_text())
    buckets = int(cfg["smoke_data"]["user_buckets"])
    valid_start, test_start = (int(cfg["split"][k]) for k in ("valid_start_ms", "test_start_ms"))
    bucket = (pl.col("user").cast(pl.UInt64) * 2654435761) % (2**32) % buckets
    rows = (
        pl.read_parquet(src.interactions)
        .filter((pl.col("period") == 0) & (bucket == 0))
        .join(pl.read_parquet(src.users), on="user")
        .join(pl.read_parquet(src.items).select("item", "parent_asin"), on="item")
        .select(
            "user_id",
            "parent_asin",
            "ts",
            "pos",  # training rows are the first rows of each user: positions stay 0..n-1
            period=pl.when(pl.col("ts") < valid_start)
            .then(0)
            .when(pl.col("ts") < test_start)
            .then(1)
            .otherwise(2)
            .cast(pl.Int8),
        )
    )
    interactions, items, users = build_tables(rows)
    dst.processed.mkdir(parents=True, exist_ok=True)
    # The stand-in's items keep their real text vectors, if those have been computed.
    source_vectors = src.processed / "item_text_emb.npy"
    if source_vectors.exists():
        real = pl.read_parquet(src.items).select("parent_asin", real_item="item")
        rows_of = items.join(real, on="parent_asin", how="left", maintain_order="left")
        np.save(dst.processed / "item_text_emb.npy",
                np.load(source_vectors)[rows_of["real_item"].to_numpy()])  # fmt: skip
    interactions.write_parquet(dst.interactions)
    items.write_parquet(dst.items)
    users.write_parquet(dst.users)
    _copy_image_vectors(src, dst)
    record = {
        "category": dst.category,
        "smoke": True,
        "source": str(src.interactions),
        "rows": interactions.height,
        "users": users.height,
        "items": items.height,
    }
    dst.conversion.write_text(json.dumps(record, indent=2) + "\n")
    return record


def _copy_image_vectors(src: M2Paths, dst: M2Paths) -> None:
    """The stand-in's items take their real image vectors (8.12-g), when those have been computed
    and copied here (they are made on the data volume) and the stand-in has none yet."""
    for source in src.processed.glob("item_image_emb-*.npy"):
        target = dst.processed / source.name
        if target.exists():
            continue
        real = pl.read_parquet(src.items).select("parent_asin", real_item="item")
        rows_of = pl.read_parquet(dst.items).sort("item").join(real, on="parent_asin", how="left",
                                                  maintain_order="left")  # fmt: skip
        np.save(target, np.load(source)[rows_of["real_item"].to_numpy()])
