"""Milestone 2's tables, built from result files (never typed by hand)."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl


def specgr_table(record: dict) -> pl.DataFrame:
    """The data counts next to SpecGR's Table A2 and its item order (results/m2/dataset/)."""
    return pl.DataFrame(
        [{"count": name, **{k: str(v) for k, v in row.items()}} for name, row in
         record["specgr_comparison"].items()]
    )  # fmt: skip


def case_count_table(record: dict) -> pl.DataFrame:
    """Rows, cases and the counts of 8.3-b and 8.3-g per period."""
    return pl.DataFrame(
        [{"period": period, **block} for period, block in record["case_counts"]["periods"].items()],
        strict=False,
    )


def item_text_table(record: dict) -> pl.DataFrame:
    text = record["item_text"]
    return pl.DataFrame(
        [{"items": group, **text[group]} for group in
         ("all_items", "items_with_training_row", "items_without_training_row")]
    )  # fmt: skip


def _load(results_dir: Path, split: str, rung: str) -> list[dict]:
    files = sorted((Path(results_dir) / split).glob(f"{rung}-*.json"))
    rows = [json.loads(f.read_text()) for f in files]
    return [r for r in rows if not (r.get("dirty") or r.get("smoke"))]


def valid_table(results_dir: Path, rung: str, keys: tuple[str, ...] = ()) -> pl.DataFrame:
    """Validation results of a rung, one row per result file (clean commits only), best
    validation NDCG@10 first. `keys`: configuration keys of the rung's section to show."""
    rows = []
    for r in _load(results_dir, "valid", rung):
        section = r["config"].get(rung, {})
        m = r["metrics"]
        row = {"config": r["config_hash"], "seed": r.get("seed")}
        row |= {k: section.get(k) for k in keys}
        row |= {
            "ndcg@10": m["all"]["ndcg@10"],
            "recall@10": m["all"]["recall@10"],
            "recall@50": m["all"]["recall@50"],
            "ndcg@50": m["all"]["ndcg@50"],
            "recall@50_seen": m["seen"]["recall@50"],
            "recall@50_unseen": m["unseen"]["recall@50"],
        }
        if "best_epoch" in r:
            row |= {
                "best_epoch": r["best_epoch"],
                "epochs": r["epochs"],
                "seconds": r.get("seconds_this_run"),
            }
        rows.append(row)
    if not rows:
        return pl.DataFrame()
    return pl.DataFrame(rows, strict=False).sort("ndcg@10", descending=True)


def slices_table(record: dict | Path) -> pl.DataFrame:
    """The error analysis of one run (8.3-e): Recall@50 and NDCG@10 by slice. `record` is a
    result file, its path, or the dict that gvcr.m2.runs.sasrec_slices returns."""
    if isinstance(record, Path | str):
        record = json.loads(Path(record).read_text())
    rows = []
    for name, groups in record["slices"].items():
        for label, m in groups.items():
            rows.append(
                {
                    "slice": name,
                    "group": label,
                    "share": m["share"],
                    "cases": m["cases"],
                    "recall@10": m.get("recall@10"),
                    "ndcg@10": m.get("ndcg@10"),
                    "recall@50": m.get("recall@50"),
                    "ndcg@50": m.get("ndcg@50"),
                }
            )
    return pl.DataFrame(rows, strict=False)
