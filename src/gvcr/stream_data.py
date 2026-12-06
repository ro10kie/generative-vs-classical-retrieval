"""Offline side of the streaming path (docs/design.md, 6.5): the time-ordered replay files, the
replay's sizes, and the session windows the online store must hold, for the parity check.

Replay order is (ts, session, pos): within a session, time never decreases in file order, so
every session keeps its file order. The replay is split at the local validation split's cut
(section 4.1): events before it, then the validation week.

A window is what the Flink job keeps per session (streaming/src/gvcr_stream/window.py): for a
session with at least one click before a time, its click count, the time of its last click and
its last `window` clicks in file order (the order of gvcr.click_protocol).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from gvcr.data import TYPE_CODES
from gvcr.paths import Paths
from gvcr.provenance import file_digest, provenance, write_result
from gvcr.split import compute_split_ts

REPLAY_COLUMNS = ["session", "aid", "ts", "type"]
PARTS = ("before_cut", "from_cut")
CLICK = TYPE_CODES["clicks"]


def sha256_file(path: Path) -> str:
    """Full SHA-256 of a file, read in chunks (the replay files are over a gigabyte)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def stream_dir(cfg: dict) -> Path:
    return Paths.from_config(cfg).data / "stream"


def replay_path(cfg: dict, part: str) -> Path:
    return stream_dir(cfg) / f"replay-{part}.parquet"


def replay_cut(cfg: dict) -> int:
    """The validation split's cut (ms): the first replay part has the events before it."""
    return compute_split_ts(
        pl.scan_parquet(Paths.from_config(cfg).train), int(cfg["split"]["days"])
    )


def replay_order(events: pl.LazyFrame) -> pl.LazyFrame:
    return events.sort("ts", "session", "pos").select(REPLAY_COLUMNS)


def offline_windows(
    events: pl.LazyFrame, window: int, before_ts: int | None = None
) -> pl.DataFrame:
    """One row per session with a click before `before_ts` (all clicks if None): session,
    count, last_ts, aids (the last `window` clicks, oldest first), sorted by session."""
    clicks = events.filter(pl.col("type") == CLICK)
    if before_ts is not None:
        clicks = clicks.filter(pl.col("ts") < before_ts)
    return (
        clicks.sort("session", "pos")
        .group_by("session", maintain_order=True)
        .agg(
            pl.len().cast(pl.Int32).alias("count"),
            pl.col("ts").last().alias("last_ts"),
            pl.col("aid").tail(window).cast(pl.Int32).alias("aids"),
        )
        .collect()
    )


def compare_windows(expected: pl.DataFrame, stored: pl.DataFrame, examples: int = 5) -> dict:
    """Exact comparison of two window tables (columns of `offline_windows`)."""
    j = expected.join(stored, on="session", how="full", suffix="_stored", coalesce=True)
    missing = j.filter(pl.col("count_stored").is_null())
    extra = j.filter(pl.col("count").is_null())
    both = j.filter(pl.col("count").is_not_null() & pl.col("count_stored").is_not_null())
    # ne_missing: a null on one side counts as a difference (plain != gives null, and the
    # filter would drop the row).
    differ = both.filter(
        pl.col("count").ne_missing(pl.col("count_stored"))
        | pl.col("last_ts").ne_missing(pl.col("last_ts_stored"))
        | pl.col("aids").ne_missing(pl.col("aids_stored"))
    )
    duplicated = int(expected["session"].is_duplicated().sum()) + int(
        stored["session"].is_duplicated().sum()
    )

    def first(df: pl.DataFrame) -> list[int]:
        return df.sort("session")["session"].head(examples).to_list()

    out = {
        "expected": expected.height,
        "stored": stored.height,
        "missing": missing.height,
        "extra": extra.height,
        "differ": differ.height,
        "duplicated": duplicated,
        "examples": {"missing": first(missing), "extra": first(extra), "differ": first(differ)},
    }
    out["equal"] = (
        out["missing"] == out["extra"] == out["differ"] == duplicated == 0
        and expected.height == stored.height
    )
    return out


def replay_stats(events: pl.LazyFrame, window: int) -> dict:
    """The sizes behind the design (6.5): rates, sessions, window contents and the gaps between
    a session's consecutive clicks."""
    ts = (
        events.select(
            pl.col("ts").min().alias("lo"), pl.col("ts").max().alias("hi"), pl.len().alias("n")
        )
        .collect()
        .row(0, named=True)
    )
    span_s = (ts["hi"] - ts["lo"]) / 1000
    per_s = events.group_by(pl.col("ts") // 1000).len().select(pl.col("len").max()).collect().item()
    per_min = (
        events.group_by(pl.col("ts") // 60_000).len().select(pl.col("len").max()).collect().item()
    )
    s = (
        events.group_by("session")
        .agg(
            ((pl.col("ts").max() - pl.col("ts").min()) / 86_400_000).alias("days"),
            (pl.col("type") == CLICK).sum().cast(pl.Int64).alias("clicks"),
        )
        .collect()
    )
    clicks = s["clicks"]
    # A plain shift rather than a window expression: polars' streaming window node stalled on
    # the full data (2026-12-04).
    gaps = (
        events.filter(pl.col("type") == CLICK)
        .sort("session", "pos")
        .select(
            pl.col("ts").diff().alias("gap"),
            (pl.col("session") == pl.col("session").shift(1)).alias("same"),
        )
        .filter(pl.col("same"))
        .collect()["gap"]
    )
    gap_s = gaps / 1000
    # Replay order keeps a session's file order only if its times never decrease in file order.
    order = (
        events.sort("session", "pos")
        .select(
            pl.col("ts").diff().alias("d"),
            (pl.col("session") == pl.col("session").shift(1)).alias("same"),
        )
        .filter(pl.col("same"))
        .select(
            (pl.col("d") < 0).sum().alias("decreasing"), (pl.col("d") == 0).sum().alias("equal")
        )
        .collect()
        .row(0, named=True)
    )
    if order["decreasing"]:
        raise ValueError(f"{order['decreasing']} events go back in time within their session")
    return {
        "neighbours_with_equal_ts": order["equal"],
        "events": ts["n"],
        "span_days": span_s / 86_400,
        "events_per_s_mean": ts["n"] / span_s,
        "events_busiest_second": per_s,
        "events_per_s_busiest_minute": per_min / 60,
        "sessions": s.height,
        "session_days": {q: s["days"].quantile(q) for q in (0.5, 0.9)} | {"max": s["days"].max()},
        "clicks": int(clicks.sum()),
        "share_sessions_over_window": float((clicks > window).mean()),
        "share_clicks_after_window": float(
            (clicks - window).clip(lower_bound=0).sum() / clicks.sum()
        ),
        "window_clicks": int(clicks.clip(upper_bound=window).sum()),
        "click_gap_s": {q: gap_s.quantile(q) for q in (0.01, 0.1, 0.5)}
        | {f"share_le_{x}s": float((gaps <= 1000 * x).mean()) for x in (1, 5, 10)},
    }


def live_sessions(sorted_ts: np.ndarray, sorted_sessions: np.ndarray) -> dict:
    """Sessions with an event in the last 30 minutes or 24 hours, every 6 hours from the end of
    the first day (None when the events span less than a day). The events in replay order."""
    live = {"samples_every_h": 6}
    first_sample = int(sorted_ts[0]) + 86_400_000
    samples = np.arange(first_sample, int(sorted_ts[-1]) + 1, 6 * 3_600_000)
    for name, idle_ms in (("30min", 1_800_000), ("24h", 86_400_000)):
        if not len(samples):
            live[name] = None
            continue
        counts = []
        for t in samples:
            lo, hi = np.searchsorted(sorted_ts, [t - idle_ms, t], side="right")
            counts.append(len(np.unique(sorted_sessions[lo:hi])))
        counts = np.array(counts)
        live[name] = {
            "min": int(counts.min()),
            "median": float(np.median(counts)),
            "max": int(counts.max()),
        }
    return live


def prepare_replay(cfg: dict) -> Path:
    """Write the two time-ordered replay files and a result file with their sizes."""
    p = Paths.from_config(cfg)
    window = int(cfg["two_tower"]["window"])
    cut = replay_cut(cfg)
    # The sizes first: they include the check that no session goes back in time, without
    # which the replay order would not keep each session's order.
    stats = replay_stats(pl.scan_parquet(p.train), window)
    stream_dir(cfg).mkdir(parents=True, exist_ok=True)
    files = {}
    for part, keep in zip(PARTS, (pl.col("ts") < cut, pl.col("ts") >= cut), strict=True):
        df = replay_order(pl.scan_parquet(p.train).filter(keep)).collect()
        path = replay_path(cfg, part)
        df.write_parquet(path, row_group_size=1_000_000)
        files[part] = {
            "path": str(path),
            "events": df.height,
            "first_ts": df["ts"][0],
            "last_ts": df["ts"][-1],
        }
        del df
        files[part]["sha256"] = sha256_file(path)
    # One step at a time, to keep the laptop's memory free: the full data is 216.7M events.
    ordered = pl.read_parquet([replay_path(cfg, part) for part in PARTS], columns=["ts", "session"])
    stats["live_sessions"] = live_sessions(ordered["ts"].to_numpy(), ordered["session"].to_numpy())
    del ordered
    record = {
        "kind": "stream_replay",
        **provenance(cfg, None),
        "data_stats_digest": file_digest(p.stats),
        "cut_ts": cut,
        "window": window,
        "files": files,
        "stats": stats,
    }
    return write_result(p.results / "stream" / "replay.json", record)


def first_week_end(cfg: dict) -> int:
    """Seven days after the first event (ms): the end of the recovery test's replay (6.5-g)."""
    first = pl.scan_parquet(Paths.from_config(cfg).train).select(pl.col("ts").min()).collect()
    return int(first.item()) + 7 * 86_400_000


def write_expected_windows(cfg: dict, at: str) -> Path:
    """The windows the store must hold at the cut ("cut"), after the full replay ("end"), or
    after the first week ("week1", the recovery test, which also gets its own replay file of the
    events before that time, `replay-week1.parquet`)."""
    p = Paths.from_config(cfg)
    before = {"cut": replay_cut, "week1": first_week_end}.get(at, lambda _: None)(cfg)
    out = offline_windows(pl.scan_parquet(p.train), int(cfg["two_tower"]["window"]), before)
    path = stream_dir(cfg) / f"expected-{at}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(path)
    extra = {}
    if at == "week1":
        week = replay_path(cfg, "week1")
        replay_order(
            pl.scan_parquet(p.train).filter(pl.col("ts") < before)
        ).collect().write_parquet(week, row_group_size=1_000_000)
        extra = {"replay_file": str(week), "replay_sha256": sha256_file(week)}
    record = {
        "kind": "stream_expected_windows",
        **provenance(cfg, None),
        "data_stats_digest": file_digest(p.stats),
        "at": at,
        "before_ts": before,
        "window": int(cfg["two_tower"]["window"]),
        "sessions": out.height,
        "clicks": int(out["count"].sum()),
        "window_clicks": int(out["aids"].list.len().sum()),
        "sha256": sha256_file(path),
        **extra,
    }
    write_result(path.with_suffix(".json"), record)
    return path


def write_parity(cfg: dict, at: str, label: str) -> Path:
    """Compare a dump of the store (`stored-<at>-<label>.parquet`, from streaming/) with the
    expected windows, and record the result (docs/design.md, 6.5-g)."""
    p = Paths.from_config(cfg)
    expected_path = stream_dir(cfg) / f"expected-{at}.parquet"
    stored_path = stream_dir(cfg) / f"stored-{at}-{label}.parquet"
    result = compare_windows(pl.read_parquet(expected_path), pl.read_parquet(stored_path))
    record = {
        "kind": "stream_parity",
        **provenance(cfg, None),
        "at": at,
        "label": label,
        "expected_sha256": sha256_file(expected_path),
        "stored_sha256": sha256_file(stored_path),
        **result,
    }
    return write_result(p.results / "stream" / f"parity-{at}-{label}.json", record)


# A run counts only if the producer kept its schedule (docs/design.md, 6.5-f): it achieved at
# least 99% of the offered rate (as in 6.4-g) and was at most 1 ms behind schedule at its 99th
# percentile.
MIN_ACHIEVED = 0.99
MAX_LATE_P99_US = 1_000


def flink_backlog(samples: list[dict], warmup_end_us: float, send_end_us: float) -> dict:
    """Where a run's backlog waits, from samples of the job's two vertices (the source chain,
    which reads Kafka and sends the clicks on, and the keyed window function). `in_flight`: clicks
    the source chain has sent that the keyed function has not read, i.e. waiting in the buffers
    between them; at the last sample at or before the producer's last event, and the largest.
    Busy and backpressured ratios: means over the subtasks, averaged over the samples between the
    end of the warm-up and the producer's last event (Flink averages each over the preceding
    60 s). `source_out_pool_max`: the fullest output
    buffer pool of a source subtask in any sample. Samples are up to 10 s old (Flink's metric
    refresh); the counters of one sample come from the same refresh."""

    def split(sample):
        source = next(v for v in sample["vertices"] if v["name"].startswith("Source"))
        keyed = next(v for v in sample["vertices"] if v is not source)
        return source, keyed

    in_flight = [
        (s["t_us"], split(s)[0]["write_records"] - split(s)[1]["read_records"]) for s in samples
    ]
    before_end = [n for t, n in in_flight if t <= send_end_us]
    measured = [split(s) for s in samples if warmup_end_us <= s["t_us"] <= send_end_us]

    def mean_of(values):
        values = [v for v in values if v is not None]
        return float(np.mean(values)) if values else None

    return {
        "in_flight_at_send_end": before_end[-1] if before_end else None,
        "in_flight_max": max(n for _, n in in_flight),
        "source_busy": mean_of([src["busy_ratio_mean"] for src, _ in measured]),
        "keyed_busy": mean_of([k["busy_ratio_mean"] for _, k in measured]),
        "source_backpressured": mean_of([src["backpressured_ratio_mean"] for src, _ in measured]),
        "source_out_pool_max": max((split(s)[0].get("outPoolUsage_max") or 0.0) for s in samples),
        "samples_measured": len(measured),
    }


def summarize_latency(cfg: dict, raw: Path, label: str) -> Path:
    """Summarise a latency grid (streaming/bin/latency_grid.sh output, one JSON line per run):
    per configuration and offered rate, the median and range over the rounds of the latency
    percentiles and the achieved rate, whether every round kept the producer's schedule, and how
    long after the producer's last event the job's last write came (a job that keeps up writes
    within its latency; a job that falls behind works through its backlog for longer). Where the
    runs carry samples of the source's unread Kafka records (`pending_records`, [time us, count
    or None]), also the count at the end of the warm-up, at the producer's last event, and the
    largest: the last sample at or before each time, None if there is none. A run is
    `consistent` when the job's statistics come from one writer per partition and count the clicks
    the producer sent, the measured ones too, with no negative latency; a restart of the job in
    the middle of a run would add writers and count clicks twice. Where they carry
    samples of the job's vertices (`flink_samples`, bin/flink_sample.py), also `flink`: see
    flink_backlog."""
    runs = [json.loads(line) for line in raw.read_text().splitlines() if line.strip()]
    for r in runs:
        p = r["producer"]
        r["kept_schedule"] = (
            p["achieved_rate"] >= MIN_ACHIEVED * p["offered_rate"]
            and p["late_us"]["0.99"] <= MAX_LATE_P99_US
        )
        send_end_us = p["start_us"] + p["seconds"] * 1e6
        r["last_write_after_send_s"] = (r["job"]["last_write_us"] - send_end_us) / 1e6
        job = r["job"]
        r["consistent"] = (
            job.get("writers") == r.get("partitions")
            and job.get("clicks") == p.get("clicks")
            and job["measured_clicks"] == p.get("measured_clicks")
            and job["negative"] == 0
        )
        samples = [(t, n) for t, n in r.get("pending_records", []) if n is not None]
        if samples:

            def at(t_us, samples=samples):
                before = [n for t, n in samples if t <= t_us]
                return before[-1] if before else None

            warmup_end_us = p["start_us"] + p.get("warmup_s", 0) * 1e6
            r["pending"] = {
                "at_warmup_end": at(warmup_end_us),
                "at_send_end": at(send_end_us),
                "max": max(n for _, n in samples),
            }
        if r.get("flink_samples"):
            r["flink"] = flink_backlog(
                r["flink_samples"], p["start_us"] + p.get("warmup_s", 0) * 1e6, send_end_us
            )
    rows = []
    for key in sorted({(r["config"], r["rate"]) for r in runs}):
        group = [r for r in runs if (r["config"], r["rate"]) == key]

        def spread(values):
            values = sorted(values)
            return {"median": float(np.median(values)), "min": values[0], "max": values[-1]}

        latency = {
            name: spread([r["job"]["latency_ms"][q] for r in group])
            for name, q in (("p50_ms", "0.5"), ("p99_ms", "0.99"), ("p999_ms", "0.999"))
        }
        pending = None
        if all(r.get("pending") and None not in r["pending"].values() for r in group):
            pending = {k: spread([r["pending"][k] for r in group]) for k in group[0]["pending"]}
        rows.append(
            {
                "config": key[0],
                "rate": key[1],
                "rounds": len(group),
                "warmup_s": sorted({r["producer"].get("warmup_s") for r in group}),
                **latency,
                "achieved_rate": spread([r["producer"]["achieved_rate"] for r in group]),
                "last_write_after_send_s": spread([r["last_write_after_send_s"] for r in group]),
                "pending_records": pending,
                "producer_late_p99_us_max": max(r["producer"]["late_us"]["0.99"] for r in group),
                "measured_clicks": sum(r["job"]["measured_clicks"] for r in group),
                "negative_latencies": sum(r["job"]["negative"] for r in group),
                "all_rounds_kept_schedule": all(r["kept_schedule"] for r in group),
                "all_rounds_consistent": all(r["consistent"] for r in group),
            }
        )
    record = {
        "kind": "stream_latency",
        **provenance(cfg, None),
        "label": label,
        "raw_sha256": sha256_file(raw),
        "rule": {"min_achieved": MIN_ACHIEVED, "max_late_p99_us": MAX_LATE_P99_US},
        "rows": rows,
        "runs": runs,
    }
    return write_result(Paths.from_config(cfg).results / "stream" / f"latency-{label}.json", record)
