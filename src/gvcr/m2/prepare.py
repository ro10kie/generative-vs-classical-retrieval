"""Data preparation of milestone 2: what scripts/m2_prepare.py and notebooks/m2_01 call.

Converts and checks the split files (gvcr.m2.data; for the smoke configuration, builds the
stand-in, gvcr.m2.smoke), then counts without any prediction (docs/design.md, 8.3-i, step 1):
the cases and their unseen share against SpecGR's Table A2 (8.3-b), the same-timestamp cases
(8.3-g), the cases the history cap cuts, and the items with a title and a description (8.2).
The counts go to <results_dir>/dataset/<category>.json.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from gvcr.m2.data import M2Paths, convert, item_text_counts
from gvcr.m2.harness import case_counts, load_dataset
from gvcr.m2.heldout import log_count_read
from gvcr.m2.published import SPECGR_ITEM_ORDER, SPECGR_TABLE_A2
from gvcr.m2.smoke import make_smoke_data
from gvcr.provenance import code_digest, provenance, write_result


def compare_with_specgr(category: str, counts: dict) -> dict:
    """Our counts, rounded as SpecGR's Table A2 gives them, next to the table, and the item
    counts next to SpecGR's configuration files."""
    items, periods = counts["items"], counts["periods"]
    ours = {
        "items_k": round(items["all"] / 1000, 1),
        "unseen_items_share": round(items["without_training_row"] / items["all"], 3),
        "train_examples_k": round(periods["train"]["cases"] / 1000, 1),
        "valid_cases_k": round(periods["valid"]["cases"] / 1000, 1),
        "valid_unseen_share": round(periods["valid"]["unseen_share"], 3),
        "test_cases_k": round(periods["test"]["cases"] / 1000, 1),
        "test_unseen_share": round(periods["test"]["unseen_share"], 3),
    }
    table = SPECGR_TABLE_A2.get(category, {})
    out = {
        name: {"ours": value, "specgr": table.get(name), "matches": table.get(name) == value}
        for name, value in ours.items()
    }
    order = SPECGR_ITEM_ORDER.get(category, {})
    for name, value in (
        ("train_items", items["with_training_row"]),
        ("valid_catalogue", items["valid_catalogue"]),
    ):
        out[name] = {"ours": value, "specgr": order.get(name), "matches": order.get(name) == value}
    return out


def prepare(cfg: dict, force: bool = False) -> dict:
    paths = M2Paths.from_config(cfg)
    conversion = make_smoke_data(cfg, force) if cfg.get("smoke") else convert(cfg, force)
    # The test period is read for counts without any prediction (8.3-i, step 1), and logged.
    ds = load_dataset(cfg, allow_heldout=True)
    cap = int(cfg["eval"]["history_cap"])
    counts = case_counts(ds, cap)
    log_count_read(cfg, "case counts: cases, unseen share, cut, same-timestamp (8.3-b, 8.3-g)")
    # The smoke stand-in has no metadata of its own; its items are items of the real category.
    meta_dir = Path(cfg["smoke_data"]["source_data_dir"]) if cfg.get("smoke") else paths.data
    meta_file = M2Paths(meta_dir, paths.results, paths.category).meta_file
    record = {
        "experiment": "m2_data",
        "category": paths.category,
        "history_cap": cap,
        "conversion": conversion,
        "case_counts": counts,
        "specgr_comparison": compare_with_specgr(paths.category, counts),
        "item_text": item_text_counts(meta_file, pl.read_parquet(paths.items)),
        "code_digest": code_digest("m2/data", "m2/harness", "m2/smoke", "m2/prepare"),
        **provenance(cfg, seed=None),
    }
    write_result(paths.results / "dataset" / f"{paths.category}.json", record)
    return record
