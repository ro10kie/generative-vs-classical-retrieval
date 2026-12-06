"""Figures for readers, drawn from the same result tables as the README (never from typed numbers).

uv run python scripts/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no display
import matplotlib.pyplot as plt
import polars as pl

COLORS = {"default": "#1f77b4", "low": "#d62728"}


def stream_latency_vs_delay(latency: list[dict], delay: pl.DataFrame, out: Path) -> Path:
    """Two panels. Left: event-to-feature latency (p50 and p99, median over the rounds) against
    the offered rate, per configuration, at every rate of the grid. Right: the
    two-tower's click Recall@20 against the feature delay of the delay study (mean over seeds),
    on the same time axis, with the measured p99 of each configuration at OTTO's own rate.

    `latency`: the `rows` of a results/m1/stream/latency-<grid>.json; `delay`: the README's
    delay table (gvcr.report.delay_table)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    configs = sorted({r["config"] for r in latency})
    for config in configs:
        rows = sorted((r for r in latency if r["config"] == config), key=lambda r: r["rate"])
        rates = [r["rate"] for r in rows]
        color = COLORS.get(config)
        left.plot(
            rates,
            [r["p50_ms"]["median"] / 1000 for r in rows],
            "o-",
            color=color,
            label=f"{config}, p50",
        )
        left.plot(
            rates,
            [r["p99_ms"]["median"] / 1000 for r in rows],
            "s--",
            color=color,
            label=f"{config}, p99",
        )
    left.set_xscale("log")
    left.set_yscale("log")
    left.set_xlabel("offered events per second")
    left.set_ylabel("event to store write (s)")
    left.set_title("Streaming path: event-to-feature latency")
    left.legend(fontsize=8)
    left.grid(True, which="both", alpha=0.3)

    d = delay.sort("delay_s")
    shown = d.filter(pl.col("delay_s") > 0)  # a log axis has no 0; no delay is the line
    right.plot(
        shown["delay_s"], shown["recall_mean"], "o-", color="black", label="delay study (3 seeds)"
    )
    no_delay = d.filter(pl.col("delay_s") == 0)["recall_mean"]
    if len(no_delay):
        right.axhline(no_delay.item(), color="gray", linestyle=":", label="no delay")
    for config in configs:
        lowest = min((r for r in latency if r["config"] == config), key=lambda r: r["rate"])
        right.axvline(
            lowest["p99_ms"]["median"] / 1000,
            color=COLORS.get(config),
            linestyle="--",
            label=f"{config} p99 at {lowest['rate']}/s",
        )
    right.set_xscale("log")
    right.set_xlabel("feature delay (s)")
    right.set_ylabel("click Recall@20")
    right.set_title("Two-tower: recall against feature delay")
    right.legend(fontsize=8)
    right.grid(True, which="both", alpha=0.3)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
