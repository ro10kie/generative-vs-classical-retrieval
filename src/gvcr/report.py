"""Result tables built from result files (never typed by hand)."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

LADDER = ["popularity", "covisit_rules", "gbdt"]  # extended at each checkpoint
README_START = "<!-- results:m1:start -->"
README_END = "<!-- results:m1:end -->"


def load_results(
    results_dir: Path, split: str = "valid", include_dirty: bool = False
) -> list[dict]:
    files = sorted((results_dir / split).glob("*.json"))
    rows = [json.loads(f.read_text()) for f in files]
    return [r for r in rows if include_dirty or not (r.get("dirty") or r.get("smoke"))]


def results_table(
    results_dir: Path, split: str = "valid", include_dirty: bool = False
) -> pl.DataFrame:
    """One row per result file, ladder order; Recall@20 per type, the weighted score, NDCG@20."""
    rows = []
    for r in load_results(results_dir, split, include_dirty):
        rec, ndcg = r["metrics"]["recall@20"], r["metrics"]["ndcg@20"]
        rows.append(
            {
                "rung": r["rung"],
                "pad": r["config"].get("rules", {}).get("pad"),  # None: the rung does not pad
                "setting": r["config"].get("eval", {}).get("setting", "competition"),
                "score": rec["total"],
                "recall_clicks": rec["clicks"],
                "recall_carts": rec["carts"],
                "recall_orders": rec["orders"],
                "ndcg_orders": ndcg["orders"],
                "sessions": r["sessions"],
                "commit": r["commit"],
                "config": r["config_hash"],
            }
        )
    if not rows:
        return pl.DataFrame()
    order = {name: i for i, name in enumerate(LADDER)}
    return (
        pl.DataFrame(rows)
        .with_columns(_o=pl.col("rung").replace_strict(order, default=len(order)))
        .sort("_o", "pad", descending=[False, True])
        .drop("_o")
    )


def to_markdown(table: pl.DataFrame) -> str:
    cols = table.columns
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in table.iter_rows():
        cells = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def update_readme(readme: Path, table: pl.DataFrame) -> None:
    """Replace the block between the results markers in the README."""
    text = readme.read_text()
    start, end = text.index(README_START) + len(README_START), text.index(README_END)
    readme.write_text(text[:start] + "\n" + to_markdown(table) + "\n" + text[end:])
