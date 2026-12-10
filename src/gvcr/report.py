"""Result tables built from result files (never typed by hand)."""

from __future__ import annotations

import json
import re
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
        n_tower = int(r["config"].get("gbdt", {}).get("n_tower", 0))
        rows.append(
            {
                "rung": r["rung"],
                "pad": r["config"].get("rules", {}).get("pad"),  # None: the rung does not pad
                # two-tower items added per session as GBDT candidates (0: none)
                "two_tower": n_tower,
                # whether that two-tower model left a session's own targets out of its in-batch
                # negatives (docs/design.md, 6.1-f); None without two-tower candidates
                "reject_session": _reject_session(r["config"]) if n_tower else None,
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
        .sort(
            "_o",
            "pad",
            "two_tower",
            "reject_session",
            descending=[False, True, False, False],
            nulls_last=True,
        )
        .drop("_o")
    )


def _reject_session(config: dict) -> bool:
    """The two-tower setting of docs/design.md, 6.1-f, as a result file's configuration has it
    (absent: off)."""
    return bool(config.get("two_tower", {}).get("reject_session_targets", False))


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
                    "reject_session": tc.get("reject_session_targets", False),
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
    keys = ["logq", "n_uniform", "reject_session", "epochs", "temperature", "config"]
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
    """HNSW against exact search, per model and ef_search (gvcr.ann)."""
    rows = []
    for r in load_results(results_dir, "valid", include_dirty):
        if r.get("experiment") != "ann":
            continue
        for ef, m in r["by_ef_search"].items():
            rows.append(
                {
                    "reject_session": _reject_session(r["config"]),
                    "config": r["config_hash"],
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
    return pl.DataFrame(rows).sort("reject_session", "ef_search") if rows else pl.DataFrame()


SLICE_KINDS = ["all", "repeat", "last", "earlier", "new"]  # row order (gvcr.click_slices)


def click_slices_table(results_dir: Path, include_dirty: bool = False) -> pl.DataFrame:
    """Click recall by kind of target (docs/design.md, 4.6): one row per model configuration and
    kind, mean and spread of the model's Recall@20 over its seeds (sd is null for one seed), next
    to the two reference lists. `history` does not depend on the model."""
    rows = []
    for r in load_results(results_dir, "valid", include_dirty):
        if r.get("experiment") != "click_slices":
            continue
        tc = r["config"]["two_tower"]
        for kind in SLICE_KINDS:
            m = r["slices"]["by_kind"][kind]
            rows.append(
                {
                    "logq": tc["logq"],
                    "n_uniform": tc["n_uniform"],
                    "reject_session": tc.get("reject_session_targets", False),
                    "config": r["config_hash"],
                    "kind": kind,
                    "seed": r["seed"],
                    "share": m["share"],
                    "recall": m["recall"],
                    "history": m["recall_history"],
                    "history_then_model": m["recall_history_then_model"],
                    "targets": m["targets"],
                    "commit": r["commit"],
                }
            )
    if not rows:
        return pl.DataFrame()
    order = {kind: i for i, kind in enumerate(SLICE_KINDS)}
    return (
        pl.DataFrame(rows)
        .group_by("logq", "n_uniform", "reject_session", "config", "kind")
        .agg(
            seeds=pl.col("seed").n_unique(),
            share=pl.col("share").mean(),
            recall_mean=pl.col("recall").mean(),
            recall_sd=pl.col("recall").std(),
            history=pl.col("history").mean(),
            history_then_model=pl.col("history_then_model").mean(),
            targets=pl.col("targets").first(),
            commits=pl.col("commit").unique().sort().str.join(" "),
        )
        .with_columns(_o=pl.col("kind").replace_strict(order))
        .sort(
            ["seeds", "n_uniform", "logq", "reject_session", "config", "_o"],
            descending=[True, *[False] * 5],
        )
        .drop("_o")
    )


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
    """Replace the block between a file's `<!-- results:<block>:start/end -->` markers."""
    text = readme.read_text()
    start_marker, end_marker = f"<!-- results:{block}:start -->", f"<!-- results:{block}:end -->"
    start, end = text.index(start_marker) + len(start_marker), text.index(end_marker)
    readme.write_text(text[:start] + "\n" + to_markdown(table) + "\n" + text[end:])


def update_blocks(files: list[Path], tables: dict[str, pl.DataFrame]) -> dict[str, list[Path]]:
    """Write each table into every file of `files` that holds its block (docs/results.md holds
    every table; README.md the headline ones), and return where each went. A table with no
    result leaves its blocks as they are. A block that no file holds is an error, so that a
    renamed or missing block cannot be skipped silently."""
    texts = {f: f.read_text() for f in files}
    written = {}
    for block, table in tables.items():
        holders = [f for f, t in texts.items() if f"<!-- results:{block}:start -->" in t]
        if not holders:
            raise ValueError(f"no file holds the block {block!r}: {[str(f) for f in files]}")
        if table.is_empty():
            continue
        for f in holders:
            update_readme(f, table, block)
        written[block] = holders
    return written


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


# The load-test comparison (docs/design.md, 6.4-g).
SLO_P99_MS = 10.0  # capacity: the highest rate whose p99 stays within this in every round
SUSTAINED = 0.99  # a rate is sustained when the achieved rate is at least this share of it
# A flag, not a filter: wrk2 threads whose calibration means differ by more than this factor
# mean one thread started out of step (the unpatched wrk2's lockstep start, 6.4-g).
LOCKSTEP_RATIO = 1.5
SERVING_BASE, SERVING_OPT, SERVING_OPT_NO_GEMV = "base", "opt", "opt-g1"


def serving_runs(results_dir: Path) -> pl.DataFrame:
    """One row per campaign run and offered rate: result files labelled
    <workload>-<config>-r<round>, from images that record their commit."""
    rows = []
    for f in sorted((results_dir / "serving").glob("loadtest-*.json")):
        r = json.loads(f.read_text())
        m = re.fullmatch(r"(?P<workload>[a-z]+)-(?P<config>.+)-r(?P<round>\d+)", r["label"])
        if m is None or "build" not in r:
            continue  # not a campaign run
        if r["run"]["requests"] != f"requests-{m['workload']}.jsonl":
            raise ValueError(
                f"{f.name}: label says {m['workload']}, run used {r['run']['requests']}"
            )
        for rate, v in r["by_offered_rate"].items():
            lat = v["latency_ms"]
            cal = v.get("calibration_mean_ms") or []  # absent in files parsed before it was read
            rows.append(
                {
                    "workload": m["workload"],
                    "config": m["config"],
                    "round": int(m["round"]),
                    "commit": r["build"]["commit"][:7],
                    "offered": int(rate),
                    "achieved": v["requests_per_s"],
                    "p50": lat["p50"],
                    "p99": lat["p99"],
                    "p99_9": lat["p99.9"],
                    "overflows": v["tcp"]["TcpExt.ListenOverflows"],
                    "errors": v["non_2xx"] + v["socket_errors"],
                    "lockstep": len(cal) >= 2 and max(cal) > LOCKSTEP_RATIO * min(cal),
                }
            )
    return pl.DataFrame(rows)


def _by_rate(runs: pl.DataFrame) -> pl.DataFrame:
    """Per workload, configuration and offered rate: medians and ranges over the rounds."""
    return (
        runs.with_columns(sustained=pl.col("achieved") >= SUSTAINED * pl.col("offered"))
        .group_by("workload", "config", "offered")
        .agg(
            pl.len().alias("rounds"),
            pl.col("commit").unique().sort().str.join(","),
            pl.col("p50").median().alias("p50"),
            pl.col("p99").median().alias("p99"),
            pl.col("p99").min().alias("p99_min"),
            pl.col("p99").max().alias("p99_max"),
            pl.col("p99_9").median().alias("p99_9"),
            pl.col("achieved").median().alias("achieved"),
            pl.col("sustained").all().alias("sustained"),
            (pl.col("sustained") & (pl.col("p99") <= SLO_P99_MS)).all().alias("within_slo"),
            (pl.col("overflows") > 0).sum().alias("overflow_runs"),
            pl.col("lockstep").sum().alias("lockstep_runs"),
            pl.col("errors").sum().alias("errors"),
        )
        .sort("workload", "config", "offered")
    )


def _campaign(results_dir: Path) -> pl.DataFrame | None:
    runs = serving_runs(results_dir) if (results_dir / "serving").exists() else pl.DataFrame()
    return None if runs.is_empty() else _by_rate(runs)


def serving_table(results_dir: Path) -> pl.DataFrame:
    """The load-test table of docs/results.md: latency in ms as median (min-max) over the rounds."""
    t = _campaign(results_dir)
    if t is None or t.is_empty():
        return pl.DataFrame()
    return t.select(
        "workload",
        "config",
        "commit",
        "offered",
        "rounds",
        pl.col("achieved").round(0).cast(pl.Int64).alias("achieved"),
        pl.col("p50").round(2).cast(pl.Utf8).alias("p50_ms"),
        pl.format(
            "{} ({}-{})",
            pl.col("p99").round(2),
            pl.col("p99_min").round(2),
            pl.col("p99_max").round(2),
        ).alias("p99_ms"),
        pl.col("p99_9").round(1).cast(pl.Utf8).alias("p99.9_ms"),
        pl.when(pl.col("within_slo"))
        .then(pl.lit("yes"))
        .otherwise(pl.lit("no"))
        .alias("within_10ms"),
        "overflow_runs",
        "lockstep_runs",
        "errors",
    )


def serving_target(results_dir: Path) -> pl.DataFrame:
    """The checks of docs/design.md 6.4-g, from the campaign results, each comparing a build `b`
    with a build `a`: capacity at 10 ms (the highest rate within 10 ms in every round) and median
    p99 at one rate, with the ratios b / a.
    - opt against base, met (checkpoint 4's target) if the capacity ratio is at least 2 or the
      p99 ratio at most 0.5, p99 taken at the highest rate the baseline sustains in every round
      (on the session workload at 9,000/s, the comparison point fixed before);
    - opt against opt-g1 (the row-by-row state products), met (the path stays) if opt's p99 range
      lies below opt-g1's at the two highest rates both sustain."""
    t = _campaign(results_dir)
    if t is None or t.is_empty():
        return pl.DataFrame()

    def at(workload: str, config: str) -> pl.DataFrame:
        return t.filter((pl.col("workload") == workload) & (pl.col("config") == config))

    def capacity(rates: pl.DataFrame) -> int:
        within = rates.filter(pl.col("within_slo"))["offered"]
        return int(within.max()) if len(within) else 0

    def p99(rates: pl.DataFrame, rate: int | None) -> float | None:
        row = rates.filter(pl.col("offered") == rate)
        return row["p99"].item() if len(row) else None

    def row(workload, check, a, b, ra, rb, rate, met):
        ca, cb, pa, pb = capacity(ra), capacity(rb), p99(ra, rate), p99(rb, rate)
        return {
            "workload": workload,
            "check": check,
            "a": a,
            "b": b,
            "capacity_10ms_a": ca,
            "capacity_10ms_b": cb,
            "capacity_ratio": round(cb / ca, 2) if ca else None,
            "p99_rate": rate,
            "p99_a_ms": None if pa is None else round(pa, 2),
            "p99_b_ms": None if pb is None else round(pb, 2),
            "p99_ratio": None if pa is None or pb is None else round(pb / pa, 2),
            "met": met,
        }

    rows = []
    for workload in t["workload"].unique().sort():
        base, opt, g1 = (at(workload, c) for c in (SERVING_BASE, SERVING_OPT, SERVING_OPT_NO_GEMV))
        if not base.is_empty() and not opt.is_empty():
            if workload == "session":
                rate = 9000
            else:
                sustained = base.filter(pl.col("sustained"))["offered"]
                rate = int(sustained.max()) if len(sustained) else None
            r = row(workload, "target", SERVING_BASE, SERVING_OPT, base, opt, rate, False)
            r["met"] = (r["capacity_ratio"] or 0) >= 2 or (
                r["p99_ratio"] is not None and r["p99_ratio"] <= 0.5
            )
            rows.append(r)
        if not g1.is_empty() and not opt.is_empty():
            both = (
                opt.filter(pl.col("sustained"))
                .join(g1.filter(pl.col("sustained")), on="offered", suffix="_g1")
                .sort("offered")
                .tail(2)
            )
            met = len(both) == 2 and bool((both["p99_max"] < both["p99_min_g1"]).all())
            rate = int(both["offered"].max()) if len(both) else None
            rows.append(
                row(
                    workload,
                    "row-by-row path",
                    SERVING_OPT_NO_GEMV,
                    SERVING_OPT,
                    g1,
                    opt,
                    rate,
                    met,
                )
            )
    return pl.DataFrame(rows)


# The streaming path (docs/design.md, 6.5); result files in results/m1/stream/.


def stream_replay_table(results_dir: Path) -> pl.DataFrame:
    """Each replay through the job (streaming/bin/replay_parity.sh, its JSON lines kept as
    replay-<label>.jsonl): events, seconds from the job's start to its last write, events per
    second; for a run with the task manager killed, when, how much was unread, and the restore."""
    rows = []
    for f in sorted((results_dir / "stream").glob("replay-*.jsonl")):
        lines = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        kill = next((x for x in lines if "killed_task_manager_after_s" in x), None)
        restore = next((x for x in lines if "restored_from" in x), None)
        for x in lines:
            if "events_per_s" not in x:
                continue
            killed = kill is not None and x["run"].endswith("-a")  # the kill is in part 1
            rows.append(
                {
                    "run": x["run"],
                    "events": x["events"],
                    "clicks_written": x["clicks_written"],
                    "seconds": round(x["seconds_from_job_start"]),
                    "events_per_s": round(x["events_per_s"]),
                    "killed_after_s": str(kill["killed_task_manager_after_s"]) if killed else "-",
                    "uncommitted_at_kill": str(kill["events_unread_at_kill"]) if killed else "-",
                    "restored_from": restore["restored_from"].rsplit("/", 1)[-1]
                    if killed and restore
                    else "-",
                }
            )
    return pl.DataFrame(rows)


def stream_parity_table(results_dir: Path) -> pl.DataFrame:
    """Stored windows against the offline ones, every session (scripts/stream_data.py compare)."""
    rows = []
    for f in sorted((results_dir / "stream").glob("parity-*.json")):
        r = json.loads(f.read_text())
        if r.get("dirty") or r.get("smoke"):
            continue
        rows.append(
            {
                "at": r["at"],
                "run": r["label"],
                "commit": r["commit"],
                **{k: r[k] for k in ("expected", "stored", "missing", "extra", "differ")},
                "duplicated": r["duplicated"],
                "equal": "yes" if r["equal"] else "no",
            }
        )
    return pl.DataFrame(rows)


def _spread(d: dict, digits: int) -> str:
    return f"{d['median']:.{digits}f} ({d['min']:.{digits}f}-{d['max']:.{digits}f})"


def stream_latency_table(results_dir: Path) -> pl.DataFrame:
    """Event-to-feature latency per configuration and offered rate (scripts/stream_data.py
    latency): median (min-max) over the rounds. Percentiles are upper bucket edges. `unread_*`:
    the source's unread Kafka records at the end of the warm-up and at the producer's last event
    ("-" where the grid did not sample them)."""
    rows = []
    for f in sorted((results_dir / "stream").glob("latency-*.json")):
        r = json.loads(f.read_text())
        if r.get("dirty") or r.get("smoke"):
            continue
        commits = sorted({run["commit"] for run in r["runs"]})
        for row in r["rows"]:
            rows.append(
                {
                    "grid": r["label"],
                    "commit": ",".join(commits),
                    "config": row["config"],
                    "offered": row["rate"],
                    "rounds": row["rounds"],
                    "warmup_s": ",".join(f"{w:g}" for w in row.get("warmup_s") or []) or "-",
                    "p50_ms": _spread(row["p50_ms"], 1),
                    "p99_ms": _spread(row["p99_ms"], 1),
                    "p99.9_ms": f"{row['p999_ms']['median']:.1f}",
                    "achieved": round(row["achieved_rate"]["median"]),
                    "last_write_after_send_s": _spread(row["last_write_after_send_s"], 2),
                    **{
                        f"unread_{k}": _spread(pending[k], 0) if pending else "-"
                        for k in ("at_warmup_end", "at_send_end")
                        for pending in [row.get("pending_records")]
                    },
                    "kept_schedule": "yes" if row["all_rounds_kept_schedule"] else "no",
                    "consistent": "yes" if row.get("all_rounds_consistent") else "no",
                }
            )
    if not rows:
        return pl.DataFrame()
    return pl.DataFrame(rows).sort("grid", pl.col("config") != "default", "offered")


def stream_backlog_table(results_dir: Path) -> pl.DataFrame:
    """Where the backlog waits, per run of a grid sampled with FLINK_SAMPLES=1
    (gvcr.stream_data.flink_backlog): the source's unread Kafka records and the clicks waiting
    between the job's two vertices at the producer's last event, and the vertices' busy and
    backpressured ratios over the measured window."""
    rows = []
    for f in sorted((results_dir / "stream").glob("latency-*.json")):
        r = json.loads(f.read_text())
        if r.get("dirty") or r.get("smoke"):
            continue
        for run in r["runs"]:
            if "flink" not in run:
                continue
            fl = run["flink"]
            rows.append(
                {
                    "run": run["run"],
                    "commit": run["commit"],
                    "p50_ms": f"{run['job']['latency_ms']['0.5']:.1f}",
                    "last_write_after_send_s": f"{run['last_write_after_send_s']:.2f}",
                    "kafka_unread_at_send_end": (run.get("pending") or {}).get("at_send_end"),
                    "in_flight_at_send_end": fl["in_flight_at_send_end"],
                    "in_flight_max": fl["in_flight_max"],
                    "keyed_busy": f"{fl['keyed_busy']:.2f}",
                    "source_busy": f"{fl['source_busy']:.2f}",
                    "source_backpressured": f"{fl['source_backpressured']:.2f}",
                    "source_out_pool_max": f"{fl['source_out_pool_max']:.2f}",
                }
            )
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def stream_read_table(results_dir: Path) -> pl.DataFrame:
    """The service with the session's window in the request against reading it from the store
    (results/m1/stream/loadtest-store-{clicks,session}.json, one round each): end-to-end latency
    and the store read per batch."""
    files = {w: results_dir / "stream" / f"loadtest-store-{w}.json" for w in ("clicks", "session")}
    if not all(f.exists() for f in files.values()):
        return pl.DataFrame()
    clicks, session = (json.loads(f.read_text()) for f in files.values())
    rows = []
    for rate, c in clicks["by_offered_rate"].items():
        s = session["by_offered_rate"][rate]
        read = s["store"]["read_us"]
        rows.append(
            {
                "commit": session["build"]["commit"][:7],
                "offered": int(rate),
                "achieved_request": round(c["requests_per_s"]),
                "achieved_store": round(s["requests_per_s"]),
                **{
                    f"{q}_ms_{name}": f"{r['latency_ms'][q]:g}"
                    for q in ("p50", "p99")
                    for name, r in (("request", c), ("store", s))
                },
                "read_p50_us": round(read["p50"]),
                "read_p99_us": round(read["p99"]),
                "read_failures": s["store"]["failures"],
                "errors": c["non_2xx"] + c["socket_errors"] + s["non_2xx"] + s["socket_errors"],
            }
        )
    return pl.DataFrame(rows).sort("offered")


def m1_tables(cfg: dict, include_dirty: bool = False) -> dict[str, pl.DataFrame]:
    """All M1 result tables, keyed by their block in docs/results.md."""
    from gvcr.config import config_hash
    from gvcr.paths import Paths
    from gvcr.runs import TOWER_SECTIONS

    results = Paths.from_config(cfg).results
    frozen = config_hash("two_tower", {s: cfg[s] for s in TOWER_SECTIONS})  # all delays
    return {
        "m1": results_table(results, include_dirty=include_dirty),
        "m1-click": click_protocol_table(results, include_dirty),
        "m1-slices": click_slices_table(results, include_dirty),
        "m1-delay": delay_table(results, frozen, include_dirty),
        "m1-ann": ann_table(results, include_dirty),
        "m1-test": test_week_table(results, include_dirty),
        "m1-serving": serving_table(results),
        "m1-serving-target": serving_target(results),
        "m1-stream-replay": stream_replay_table(results),
        "m1-stream-parity": stream_parity_table(results),
        "m1-stream-read": stream_read_table(results),
        "m1-stream-latency": stream_latency_table(results),
        "m1-stream-backlog": stream_backlog_table(results),
    }
