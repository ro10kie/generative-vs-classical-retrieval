"""Convert the official split files of one category into interaction, item and user tables, and
check them (docs/design.md, 8.2 and 8.3-a).

Input, written by scripts/m2_download.py: <data_dir>/hf/benchmark/5core/timestamp_w_his/
<category>.{train,valid,test}.csv, with a header and the columns user_id, parent_asin, rating,
timestamp (ms) and history (the parent_asins of the user's earlier interactions, oldest first,
separated by single spaces; empty for a user's first interaction).

Output, under <data_dir>/processed/<category>/:

    interactions.parquet  one row per interaction, sorted by user, then position
        user    Int32  index into users.parquet
        item    Int32  index into items.parquet
        ts      Int64  timestamp in ms, as in the file
        pos     Int32  the number of the user's earlier interactions (the length of `history`)
        period  Int8   0 train, 1 valid, 2 test: the file the row came from
    items.parquet         item, parent_asin, first_ts, first_period, train_rows
    users.parquet         user, user_id
    conversion.json       counts, and the checks, all of which passed

Items are numbered in the order of the SHA-256 of their parent_asin. Not in the order of the
parent_asin itself: ASINs were handed out roughly in the order products were listed (on
Video_Games the rank correlation of ASIN order with an item's first interaction is 0.95), so that
order would tell which items are new, which no rung may use (docs/design.md, 8.3-e), and it would
decide ties (8.3-f). Users are numbered in the order of their user_id. An item's count of rows in
all periods is not kept: it would hold test-period counts next to the training ones.
The rating column is not kept: ratings are not model inputs (8.1). The history column is not kept
either: the checks below show that it is exactly the user's earlier rows of the table, which is
how the harness rebuilds it (gvcr.m2.harness).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from gvcr.m2.download import PINNED, local_path
from gvcr.m2.published import SITE_5CORE_K

PERIODS = ("train", "valid", "test")
CORE = 5  # every user and item of the official files has at least this many rows (8.2)


@dataclass(frozen=True)
class M2Paths:
    data: Path
    results: Path
    category: str

    @classmethod
    def from_config(cls, cfg: dict) -> M2Paths:
        return cls(
            Path(cfg["paths"]["data_dir"]),
            Path(cfg["paths"]["results_dir"]),
            cfg["data"]["category"],
        )

    def split_file(self, period: str) -> Path:
        return local_path(self.data, PINNED[self.category][period])

    @property
    def meta_file(self) -> Path:
        return local_path(self.data, PINNED[self.category]["meta"])

    @property
    def processed(self) -> Path:
        return self.data / "processed" / self.category

    @property
    def interactions(self) -> Path:
        return self.processed / "interactions.parquet"

    @property
    def items(self) -> Path:
        return self.processed / "items.parquet"

    @property
    def users(self) -> Path:
        return self.processed / "users.parquet"

    @property
    def conversion(self) -> Path:
        return self.processed / "conversion.json"


def read_split_files(files: dict[str, Path]) -> pl.DataFrame:
    """The three files as one frame: user_id, parent_asin, ts, history ("" when empty), period."""
    frames = []
    for code, period in enumerate(PERIODS):
        frame = pl.read_csv(
            files[period],
            has_header=True,
            schema={
                "user_id": pl.String,
                "parent_asin": pl.String,
                "rating": pl.Float64,
                "timestamp": pl.Int64,
                "history": pl.String,
            },
        )
        frames.append(
            frame.select(
                "user_id",
                "parent_asin",
                pl.col("timestamp").alias("ts"),
                pl.col("history").fill_null(""),
                pl.lit(code, dtype=pl.Int8).alias("period"),
            )
        )
    return pl.concat(frames)


def check_rows(
    raw: pl.DataFrame, valid_start_ms: int, test_start_ms: int
) -> tuple[pl.DataFrame, dict]:
    """The checks of 8.3-a. Returns the rows sorted by user and position, with `pos`, and the
    number of rows that fail each check (all zero for files that are as described)."""
    df = raw.with_columns(
        pos=pl.when(pl.col("history") == "")
        .then(0)
        .otherwise(pl.col("history").str.count_matches(" ", literal=True) + 1)
        .cast(pl.Int32)
    ).sort(["user_id", "pos"], maintain_order=True)

    in_period = (
        pl.when(pl.col("period") == 0)
        .then(pl.col("ts") < valid_start_ms)
        .when(pl.col("period") == 1)
        .then((pl.col("ts") >= valid_start_ms) & (pl.col("ts") < test_start_ms))
        .otherwise(pl.col("ts") >= test_start_ms)
        .fill_null(False)  # a missing timestamp is in no period
    )
    prev_item = pl.col("parent_asin").shift(1).over("user_id")
    prev_history = pl.col("history").shift(1).over("user_id")
    # By induction over positions: the history at position 0 is empty, at 1 the item at 0, and
    # at p the history at p - 1 followed by the item at p - 1. With positions 0, 1, ..., n - 1
    # for every user, this makes every history exactly the user's earlier items, in order.
    expected_history = (
        pl.when(pl.col("pos") == 0)
        .then(pl.lit(""))
        .when(pl.col("pos") == 1)
        .then(prev_item)
        .otherwise(prev_history + " " + prev_item)
    )
    # Comparisons with a missing value are missing, and .sum() skips them: every check below
    # counts a missing value as a failure, or has a check of its own for it.
    failures = df.select(
        ids_missing=(pl.col("user_id").is_null() | pl.col("parent_asin").is_null()).sum(),
        ts_missing_or_negative=(pl.col("ts").is_null() | (pl.col("ts") < 0)).sum(),
        ts_outside_file_period=(~in_period).sum(),
        positions_not_0_to_n=(pl.col("pos") != pl.int_range(pl.len()).over("user_id")).sum(),
        history_not_earlier_rows=pl.col("history").ne_missing(expected_history).sum(),
        ts_decreasing_along_user=(pl.col("ts") < pl.col("ts").shift(1).over("user_id")).sum(),
    ).row(0, named=True)
    failures["repeated_user_item_pairs"] = (
        df.height - df.select("user_id", "parent_asin").unique().height
    )
    users_below_core = df.group_by("user_id").len().filter(pl.col("len") < CORE).height
    items_below_core = df.group_by("parent_asin").len().filter(pl.col("len") < CORE).height
    failures[f"users_below_{CORE}_rows"] = users_below_core
    failures[f"items_below_{CORE}_rows"] = items_below_core
    return df, {k: int(v) for k, v in failures.items()}


def build_tables(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Interactions, items and users from rows that passed check_rows."""
    items = df.group_by("parent_asin").agg(
        first_ts=pl.col("ts").min(),
        first_period=pl.col("period").min(),
        train_rows=(pl.col("period") == 0).sum().cast(pl.Int32),
    )
    order_key = [hashlib.sha256(a.encode()).hexdigest() for a in items["parent_asin"]]
    items = (
        items.with_columns(pl.Series("order_key", order_key))
        .sort("order_key")
        .drop("order_key")
        .with_row_index("item")
        .with_columns(pl.col("item").cast(pl.Int32))
    )
    users = (
        df.select("user_id")
        .unique()
        .sort("user_id")
        .with_row_index("user")
        .with_columns(pl.col("user").cast(pl.Int32))
    )
    interactions = (
        df.join(users, on="user_id")
        .join(items.select("parent_asin", "item"), on="parent_asin")
        .select("user", "item", "ts", "pos", "period")
        .sort(["user", "pos"])
    )
    return interactions, items, users


def site_matches(count: int, site_k: float | None) -> bool:
    """Whether a count rounds to the site's figure: to one decimal of a thousand, or of a
    million when the site writes millions (gvcr.m2.published.SITE_5CORE_K)."""
    if site_k is None:
        return False
    if site_k >= 1000:
        return round(count / 1e6, 1) == round(site_k / 1000, 1)
    return round(count / 1000, 1) == site_k


def site_comparison(category: str, df: pl.DataFrame) -> dict:
    """Counts of the files next to the site's 5-core table (thousands, one decimal)."""
    counts = {
        "users": df["user_id"].n_unique(),
        "items": df["parent_asin"].n_unique(),
        "interactions": df.height,
        **{p: int((df["period"] == c).sum()) for c, p in enumerate(PERIODS)},
    }
    site = SITE_5CORE_K.get(category, {})
    return {
        name: {
            "count": n,
            "site_k": site.get(name),
            "matches": site_matches(n, site.get(name)),
        }
        for name, n in counts.items()
    }


def convert(cfg: dict, force: bool = False) -> dict:
    """Read, check and convert the split files of the configured category. Nothing is written
    unless every check passes."""
    paths = M2Paths.from_config(cfg)
    if paths.conversion.exists() and not force:
        return json.loads(paths.conversion.read_text())
    files = {p: paths.split_file(p) for p in PERIODS}
    missing = [str(f) for f in files.values() if not f.exists()]
    if missing:
        raise FileNotFoundError(f"{missing}; run scripts/m2_download.py first")
    split = cfg["split"]
    df, failures = check_rows(
        read_split_files(files), int(split["valid_start_ms"]), int(split["test_start_ms"])
    )
    if any(failures.values()):
        raise ValueError(f"the split files fail the checks of 8.3-a: {failures}")
    interactions, items, users = build_tables(df)
    paths.processed.mkdir(parents=True, exist_ok=True)
    interactions.write_parquet(paths.interactions)
    items.write_parquet(paths.items)
    users.write_parquet(paths.users)
    record = {
        "category": paths.category,
        "files": {p: str(f) for p, f in files.items()},
        "checks_failed_rows": failures,
        "site_comparison": site_comparison(paths.category, df),
    }
    paths.conversion.write_text(json.dumps(record, indent=2) + "\n")
    return record


_META_SCHEMA = {
    "parent_asin": pl.String,
    "title": pl.String,
    "features": pl.List(pl.String),
    "description": pl.List(pl.String),
    "categories": pl.List(pl.String),
}


def _has_text(column: str, is_list: bool) -> pl.Expr:
    """True when the field holds non-blank text (a list: at least one non-blank element)."""
    if is_list:
        return (
            pl.col(column)
            .list.eval(pl.element().str.strip_chars().str.len_chars() > 0)
            .list.any()
            .fill_null(False)
        )
    return (pl.col(column).str.strip_chars().str.len_chars() > 0).fill_null(False)


def item_text_counts(meta_file: Path, items: pl.DataFrame) -> dict:
    """How many items of the catalogue have a metadata record, a title, a description, features
    and categories (8.2), over all items, items with a training row and items without one."""
    meta = pl.read_ndjson(meta_file, schema=_META_SCHEMA)
    records = meta.height
    duplicates = records - meta["parent_asin"].n_unique()
    flags = meta.unique("parent_asin", keep="first").select(
        "parent_asin",
        has_record=pl.lit(True),
        has_title=_has_text("title", False),
        has_description=_has_text("description", True),
        has_features=_has_text("features", True),
        has_categories=_has_text("categories", True),
    )
    joined = items.join(flags, on="parent_asin", how="left").with_columns(
        pl.col("^has_.*$").fill_null(False),
        seen=pl.col("train_rows") > 0,
    )
    joined = joined.with_columns(
        has_title_and_description=pl.col("has_title") & pl.col("has_description")
    )
    out = {"meta_records": records, "meta_repeated_parent_asin": duplicates}
    for name, subset in (
        ("all_items", joined),
        ("items_with_training_row", joined.filter(pl.col("seen"))),
        ("items_without_training_row", joined.filter(~pl.col("seen"))),
    ):
        out[name] = {"items": subset.height} | {
            c: int(subset[c].sum())
            for c in (
                "has_record",
                "has_title",
                "has_description",
                "has_title_and_description",
                "has_features",
                "has_categories",
            )
        }
    return out
