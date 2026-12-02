"""Result tables built from result files (never typed by hand)."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

LADDER = ["popularity", "covisit_rules", "gbdt"]  # extended at each checkpoint
README_START = "<!-- results:m1:start -->"
README_END = "<!-- results:m1:end -->"
COMPETITION_RUNGS = {"popularity", "covisit_rules", "gbdt"}  # the competition metric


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
        if r.get("rung") not in COMPETITION_RUNGS:
            continue
        rec, ndcg = r["metrics"]["recall@20"], r["metrics"]["ndcg@20"]
        rows.append(
            {
                "rung": r["rung"],
                "pad": r["config"].get("rules", {}).get("pad"),  # None: the rung does not pad
                # two-tower items added per session as GBDT candidates (0: none)
                "two_tower": int(r["config"].get("gbdt", {}).get("n_tower", 0)),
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
        .sort("_o", "pad", "two_tower", descending=[False, True, False])
        .drop("_o")
    )


def _tower_runs(results_dir: Path, include_dirty: bool) -> pl.DataFrame:
    rows = []
    for r in load_results(results_dir, "valid", include_dirty):
        if r.get("experiment") != "two_tower":
            continue
        tc = r["config"]["two_tower"]
        for delay, m in r["metrics"].items():
            rows.append(
                {
                    "config": r["config_hash"],
                    "logq": tc["logq"],
                    "n_uniform": tc["n_uniform"],
                    "epochs": tc["epochs"],
                    "temperature": tc["temperature"],
                    "delay_s": int(delay.removeprefix("delay_").removesuffix("s")),
                    "seed": r["seed"],
                    "recall": m["recall"],
                    "mrr": m["mrr"],
                    "no_context": m.get("no_context_share"),
                    "commit": r["commit"],
                }
            )
    return pl.DataFrame(rows)


def _seed_summary(runs: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    return (
        runs.group_by(keys)
        .agg(
            seeds=pl.col("seed").n_unique(),
            recall_mean=pl.col("recall").mean(),
            recall_sd=pl.col("recall").std(),
            recall_min=pl.col("recall").min(),
            recall_max=pl.col("recall").max(),
            mrr_mean=pl.col("mrr").mean(),
            no_context_share=pl.col("no_context").mean(),
            commits=pl.col("commit").unique().sort().str.join(" "),
        )
        .sort(keys)
    )


def click_protocol_table(results_dir: Path, include_dirty: bool = False) -> pl.DataFrame:
    """Two-tower validation runs on the organizers' click-only protocol, no feature delay: one
    row per configuration, mean and spread over its seeds (sd is null for one seed)."""
    runs = _tower_runs(results_dir, include_dirty)
    if runs.is_empty():
        return runs
    keys = ["logq", "n_uniform", "epochs", "temperature", "config"]
    return _seed_summary(runs.filter(pl.col("delay_s") == 0), keys).sort(
        "seeds", "recall_mean", descending=[True, False]
    )


def delay_table(results_dir: Path, config_hash: str, include_dirty: bool = False) -> pl.DataFrame:
    """Recall@20 against feature delay for one configuration, over its seeds."""
    runs = _tower_runs(results_dir, include_dirty)
    if runs.is_empty():
        return runs
    out = _seed_summary(runs.filter(pl.col("config") == config_hash), ["delay_s"])
    base = out.filter(pl.col("delay_s") == 0)["recall_mean"]
    return out.with_columns(vs_no_delay=pl.col("recall_mean") - base.item()) if len(base) else out


def ann_table(results_dir: Path, include_dirty: bool = False) -> pl.DataFrame:
    """HNSW against exact search, per ef_search (gvcr.ann)."""
    rows = []
    for r in load_results(results_dir, "valid", include_dirty):
        if r.get("experiment") != "ann":
            continue
        for ef, m in r["by_ef_search"].items():
            rows.append(
                {
                    "ef_search": int(ef),
                    "overlap@20": m["overlap_at_k"],
                    "recall_ann": m["click_protocol"]["recall"],
                    "recall_exact": r["exact"]["click_protocol"]["recall"],
                    "queries_per_s": m["batch_queries_per_s"],
                    "p50_us": m["single_query"]["p50_us"],
                    "p99_us": m["single_query"]["p99_us"],
                    "targets": r["sample_targets"],
                    "commit": r["commit"],
                }
            )
    return pl.DataFrame(rows).sort("ef_search") if rows else pl.DataFrame()


def to_markdown(table: pl.DataFrame) -> str:
    if table.is_empty():
        return "*(no results yet)*"
    cols = table.columns
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in table.iter_rows():
        cells = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def update_readme(readme: Path, table: pl.DataFrame, block: str = "m1") -> None:
    """Replace the block between the README's `<!-- results:<block>:start/end -->` markers."""
    text = readme.read_text()
    start_marker, end_marker = f"<!-- results:{block}:start -->", f"<!-- results:{block}:end -->"
    start, end = text.index(start_marker) + len(start_marker), text.index(end_marker)
    readme.write_text(text[:start] + "\n" + to_markdown(table) + "\n" + text[end:])


def test_week_table(results_dir: Path, include_dirty: bool = False) -> pl.DataFrame:
    """The test-week evaluations (docs/design.md, 4.5): mean and spread over seeds."""
    rows = []
    for r in load_results(results_dir, "test", include_dirty):
        m = r["metrics"]
        recalls = [s["recall"] for s in m["per_seed"].values()]
        rows.append(
            {
                "rung": r["rung"],
                "config": r["config_hash"],
                "seeds": len(recalls),
                "recall_mean": m["recall_mean"],
                "recall_sd": m["recall_std"],
                "recall_min": min(recalls),
                "recall_max": max(recalls),
                "mrr_mean": m.get("mrr_mean"),
                "targets": r["test_targets"],
                "commit": r["commit"],
            }
        )
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def m1_tables(cfg: dict, include_dirty: bool = False) -> dict[str, pl.DataFrame]:
    """All M1 result tables, keyed by their README block."""
    from gvcr.config import config_hash
    from gvcr.paths import Paths
    from gvcr.runs import TOWER_SECTIONS

    results = Paths.from_config(cfg).results
    frozen = config_hash("two_tower", {s: cfg[s] for s in TOWER_SECTIONS})  # all delays
    return {
        "m1": results_table(results, include_dirty=include_dirty),
        "m1-click": click_protocol_table(results, include_dirty),
        "m1-delay": delay_table(results, frozen, include_dirty),
        "m1-ann": ann_table(results, include_dirty),
        "m1-test": test_week_table(results, include_dirty),
    }
