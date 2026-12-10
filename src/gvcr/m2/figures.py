"""Checkpoint 4's figures (docs/design.md, 8.12-h), drawn from the campaign's newest pair of
records (gvcr.m2.report.campaign_records), never from typed numbers.

    uv run python scripts/make_figures.py --milestone m2

- `throughput_by_batch`: cases a second against the batch size on the H100, for the beam
  search's rungs and the content two-tower, one panel a list (50 beams; 200 beams with the
  window's term).
- `cost_per_million`: the cost of a million requests on each GPU's container, for each path at
  its best batch size, at the prices the records name.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no display
import matplotlib.pyplot as plt

# A categorical palette in fixed order (validated for colour-blind separation on white); each
# line also has a marker and a direct label, since some colours are light against the page.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
TEXT, GRID = "#191919", "#e5e5e5"
DECODER = [(0, "no cache (0)", "o"), (1, "checkpoint 2 (1)", "s"),
           (2, "changes 1-2 (2)", "^"), ("graph", "CUDA graph (2)", "D"),
           ("half", "CUDA graph, bfloat16", "v")]  # fmt: skip


def _style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=8)


def _label_ends(ax, ends: list[tuple[float, float, str, str]], gap: float = 1.32) -> None:
    """Each line's name at its last point, moved up where two would overlap (the labels keep at
    least a factor `gap` between them on the log axis), joined to that point by a short leader
    in the line's colour, so a moved label still points at its own line."""
    placed: list[float] = []
    for x, y, text, color in sorted(ends, key=lambda e: e[1]):
        at = max([y, *(p * gap for p in placed if p * gap > y)]) if placed else y
        placed.append(at)
        ax.annotate(text, (x, y), xytext=(x * 1.6, at), textcoords="data", fontsize=7,
                    color=TEXT, va="center",
                    arrowprops={"arrowstyle": "-", "color": color, "linewidth": 1,
                                "shrinkA": 2, "shrinkB": 4})  # fmt: skip


def throughput_by_batch(grid: dict, out: Path) -> Path:
    """Two panels on the full grid's GPU: for each list, the cases a second of each rung and of
    the two-tower's exact scoring on the GPU, by batch size (log-log); the rows that do not fit
    end where they stop."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True, sharey=True)
    rows = grid["rows"]
    exact = sorted((r for r in rows if r["path"] == "exact" and r["fits"]),
                   key=lambda r: r["batch"])  # fmt: skip
    for ax, name in zip(axes, ("own", "reported"), strict=True):
        beams, ends = None, []
        for i, (rung, label, marker) in enumerate(DECODER):
            pts = sorted((r for r in rows if r["path"] == "decoder" and r["rung"] == rung
                          and r["list"] == name and r["fits"]), key=lambda r: r["batch"])  # fmt: skip
            if not pts:
                continue
            beams = pts[0]["beams"]
            xs, ys = [r["batch"] for r in pts], [r["cases_per_s"] for r in pts]
            ax.plot(xs, ys, marker=marker, markersize=5, linewidth=2, color=PALETTE[i])
            ends.append((xs[-1], ys[-1], label, PALETTE[i]))
        xs, ys = [r["batch"] for r in exact], [r["cases_per_s"] for r in exact]
        ax.plot(xs, ys, marker="o", markersize=5, linewidth=2, color=PALETTE[5])
        ends.append((xs[-1], ys[-1], "two-tower, exact", PALETTE[5]))
        _label_ends(ax, ends)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlim(right=max(xs) * 8)
        what = "50 beams" if name == "own" else f"{beams} beams + window's term"
        ax.set_title(f"{grid['machine'].get('gpu', '')}: {what}", fontsize=9, color=TEXT)
        ax.set_xlabel("batch size (cases)", fontsize=8, color=TEXT)
        _style(ax)
    axes[0].set_ylabel("cases a second", fontsize=8, color=TEXT)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def cost_per_million(records: list[dict], out: Path) -> Path:
    """The cost of a million requests at each path's best batch size, at each record's
    container price, and the CPU path also at the price of its cores and memory alone, since it
    uses no GPU (8.12-c); one group a path, one bar a GPU's container; a log axis."""
    from gvcr.m2.latency import ann_key
    from gvcr.m2.report import _prices

    paths = [("rung 1,\n200 beams + term", lambda r: r["path"] == "decoder" and r["rung"] == 1
              and r["list"] == "reported"),
             ("CUDA graph,\n200 beams + term", lambda r: r["path"] == "decoder"
              and r["rung"] == "graph" and r["list"] == "reported"),
             ("CUDA graph,\n50 beams", lambda r: r["path"] == "decoder" and r["rung"] == "graph"
              and r["list"] == "own"),
             ("two-tower,\nexact on the GPU", lambda r: r["path"] == "exact"),
             ("two-tower,\nindex on the CPU,\nwhole container", None),
             ("two-tower,\nindex on the CPU,\ncores and memory only", None)]  # fmt: skip
    fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
    width = 0.8 / max(1, len(records))
    for j, rec in enumerate(records):
        prices = _prices(rec)
        chosen = rec["checks"]["ann"]["chosen"]["key"]
        values = []
        for k, (_, test) in enumerate(paths):
            # The CPU path uses no GPU: priced at the whole container, and at its cores and
            # memory alone (8.12-c).
            price = prices["cores"] if k == len(paths) - 1 else prices["container"]
            if test is None:
                rows = [r for r in rec["rows"] if r["path"] == "ann" and r["fits"]
                        and r["threads"] != 1 and ann_key(r) == chosen]  # fmt: skip
            else:
                rows = [r for r in rec["rows"] if r["fits"] and test(r)]
            best = max((r["cases_per_s"] for r in rows), default=None)
            values.append(None if best is None else price / (best * 3600) * 1e6)
        xs = [i + j * width for i in range(len(paths))]
        bars = ax.bar([x for x, v in zip(xs, values, strict=True) if v is not None],
                      [v for v in values if v is not None], width=width * 0.92,
                      color=PALETTE[j], label=rec["machine"].get("gpu", "?"))  # fmt: skip
        for bar in bars:
            ax.annotate(f"${bar.get_height():.2f}", (bar.get_x() + bar.get_width() / 2,
                        bar.get_height()), xytext=(0, 2), textcoords="offset points",
                        ha="center", fontsize=7, color=TEXT)  # fmt: skip
    ax.set_xticks([i + width * (len(records) - 1) / 2 for i in range(len(paths))])
    ax.set_xticklabels([p for p, _ in paths], fontsize=8, color=TEXT)
    ax.set_yscale("log")
    ax.set_ylabel("$ per million requests", fontsize=8, color=TEXT)
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
