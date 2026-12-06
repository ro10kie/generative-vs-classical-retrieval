import numpy as np
import polars as pl
import pytest

from gvcr.data import TYPE_CODES
from gvcr.stream_data import (
    CLICK,
    compare_windows,
    live_sessions,
    offline_windows,
    replay_order,
    replay_stats,
)

CART = TYPE_CODES["carts"]


def events(rows):
    return pl.DataFrame(
        rows,
        schema={
            "session": pl.Int32,
            "pos": pl.Int16,
            "aid": pl.Int32,
            "ts": pl.Int64,
            "type": pl.Int8,
        },
        orient="row",
    )


def random_events(seed=0, sessions=200, window_hits=True):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(sessions):
        n = int(rng.integers(1, 120 if window_hits else 10))
        t = int(rng.integers(0, 10_000))
        for pos in range(n):
            t += int(rng.choice([0, 0, 1, 500, 70_000]))  # equal times within a session too
            rows.append((s, pos, int(rng.integers(0, 50)), t, int(rng.choice([0, 0, 0, 1, 2]))))
    return events(rows)


def fold_windows(df, window, before_ts=None):
    """What the stream does: walk the events in replay order and keep each session's window.
    A copy of gvcr_stream.window.add_click, which lives in the streaming environment and cannot
    be imported here; the end-to-end parity check (docs/design.md, 6.5-g) compares the two."""
    state = {}
    for s, aid, ts, typ in replay_order(df.lazy()).collect().iter_rows():
        if typ != CLICK or (before_ts is not None and ts >= before_ts):
            continue
        count, _, aids = state.get(s, (0, -1, []))
        state[s] = (count + 1, ts, (aids + [aid])[-window:])
    return pl.DataFrame(
        [(s, c, t, a) for s, (c, t, a) in state.items()],
        schema={
            "session": pl.Int32,
            "count": pl.Int32,
            "last_ts": pl.Int64,
            "aids": pl.List(pl.Int32),
        },
        orient="row",
    ).sort("session")


def test_replay_order_is_by_time_and_keeps_each_sessions_file_order():
    df = events(
        [
            (2, 0, 20, 100, CLICK),
            (2, 1, 21, 100, CLICK),  # same time as the event before: file order kept
            (1, 0, 10, 50, CLICK),
            (1, 1, 11, 100, CART),
            (1, 2, 12, 300, CLICK),
        ]
    )
    out = replay_order(df.lazy()).collect()
    assert out.columns == ["session", "aid", "ts", "type"]
    assert out["aid"].to_list() == [10, 11, 20, 21, 12]


def test_offline_windows_by_hand():
    df = events(
        [
            (1, 0, 10, 50, CLICK),
            (1, 1, 11, 60, CART),
            (1, 2, 12, 70, CLICK),
            (1, 3, 13, 80, CLICK),
            (2, 0, 20, 90, CART),  # no click: no window
        ]
    )
    w = offline_windows(df.lazy(), window=2)
    assert w.to_dicts() == [{"session": 1, "count": 3, "last_ts": 80, "aids": [12, 13]}]
    cut = offline_windows(df.lazy(), window=2, before_ts=80)
    assert cut.to_dicts() == [{"session": 1, "count": 2, "last_ts": 70, "aids": [10, 12]}]


def test_offline_windows_equal_the_stream_fold():
    df = random_events()
    middle = int(df["ts"].median())
    for before in (None, middle):
        expected = offline_windows(df.lazy(), window=51, before_ts=before)
        result = compare_windows(expected, fold_windows(df, 51, before))
        assert result["equal"], result
    assert offline_windows(df.lazy(), window=51)["count"].max() > 51  # long sessions covered


def test_compare_windows_reports_each_kind_of_difference():
    df = random_events(seed=1, window_hits=False)
    expected = offline_windows(df.lazy(), window=51)
    stored = expected.filter(pl.col("session") != 3)  # missing
    stored = pl.concat(
        [
            stored,
            pl.DataFrame(
                {"session": [999], "count": [1], "last_ts": [0], "aids": [[1]]},
                schema=stored.schema,
            ),
        ]
    )  # extra
    stored = stored.with_columns(
        aids=pl.when(pl.col("session") == 5).then(pl.col("aids").list.reverse()).otherwise("aids"),
        last_ts=pl.when(pl.col("session") == 7).then(pl.col("last_ts") + 1).otherwise("last_ts"),
    )
    r = compare_windows(expected, stored)
    assert not r["equal"]
    assert (r["missing"], r["extra"]) == (1, 1)
    assert r["examples"]["missing"] == [3] and r["examples"]["extra"] == [999]
    assert 7 in r["examples"]["differ"]
    assert compare_windows(expected, expected)["equal"]


def test_replay_stats_small():
    df = events(
        [
            (1, 0, 10, 0, CLICK),
            (1, 1, 11, 1_000, CLICK),
            (1, 2, 12, 3_000, CLICK),
            (2, 0, 20, 2_000, CART),
            (2, 1, 21, 2_000, CLICK),
        ]
    )
    ordered = replay_order(df.lazy()).collect()
    r = replay_stats(df.lazy(), 2)
    assert r["events"] == 5 and r["sessions"] == 2 and r["clicks"] == 4
    assert r["events_busiest_second"] == 2  # ts 2,000 twice
    assert r["window_clicks"] == 3  # min(3, 2) + min(1, 2)
    assert r["share_sessions_over_window"] == 0.5
    assert r["share_clicks_after_window"] == 0.25
    assert r["click_gap_s"]["share_le_1s"] == 0.5  # gaps 1 s and 2 s
    assert r["neighbours_with_equal_ts"] == 1  # session 2: cart and click at 2,000
    assert live_sessions(ordered["ts"].to_numpy(), ordered["session"].to_numpy())["24h"] is None


def test_live_sessions_counts_sessions_seen_within_the_idle_time():
    day, hour = 86_400_000, 3_600_000
    ts = np.array([0, 6 * hour, day - 20 * 60_000, day + 6 * hour])
    sessions = np.array([1, 2, 3, 3])
    r = live_sessions(ts, sessions)
    # samples at `day` and `day` + 6 h, windows (t - idle, t]: within 24 h {2, 3} then {3};
    # within 30 min {3} both times
    assert r["24h"] == {"min": 1, "median": 1.5, "max": 2}
    assert r["30min"] == {"min": 1, "median": 1.0, "max": 1}


def test_replay_stats_refuses_a_session_going_back_in_time():
    df = events([(1, 0, 10, 2_000, CLICK), (1, 1, 11, 1_000, CLICK)])
    with pytest.raises(ValueError, match="back in time"):
        replay_stats(df.lazy(), 51)


def test_compare_windows_counts_nulls_duplicates_and_heights_as_differences():
    df = random_events(seed=2, window_hits=False)
    expected = offline_windows(df.lazy(), window=51)
    nulls = expected.with_columns(
        aids=pl.when(pl.col("session") == 4).then(None).otherwise("aids"),
        last_ts=pl.when(pl.col("session") == 6).then(None).otherwise("last_ts"),
    )
    r = compare_windows(expected, nulls)
    assert not r["equal"] and r["differ"] == 2
    twice = pl.concat([expected, expected.filter(pl.col("session") == 8)])
    r = compare_windows(expected, twice)
    assert not r["equal"] and r["duplicated"] == 2


def test_the_streaming_window_size_is_the_served_models():
    from pathlib import Path

    from gvcr.config import load_config

    source = Path("streaming/src/gvcr_stream/window.py").read_text()
    window = int(load_config("configs/m1.toml")["two_tower"]["window"])
    assert f"WINDOW = {window} " in source


def test_write_parity_records_the_comparison(tmp_path):
    import json

    from gvcr.stream_data import write_parity

    cfg = {"paths": {"data_dir": str(tmp_path / "data"), "results_dir": str(tmp_path / "res")}}
    d = tmp_path / "data" / "stream"
    d.mkdir(parents=True)
    expected = offline_windows(random_events(seed=3, window_hits=False).lazy(), window=51)
    expected.write_parquet(d / "expected-end.parquet")
    expected.write_parquet(d / "stored-end-run1.parquet")
    expected.head(5).write_parquet(d / "stored-end-run2.parquet")
    good = json.loads(write_parity(cfg, "end", "run1").read_text())
    bad = json.loads(write_parity(cfg, "end", "run2").read_text())
    assert good["equal"] and good["kind"] == "stream_parity" and len(good["stored_sha256"]) == 64
    assert not bad["equal"] and bad["missing"] == expected.height - 5


def test_summarize_latency_groups_rounds_and_checks_the_schedule(tmp_path):
    import json

    from gvcr.stream_data import summarize_latency

    def run(config, rate, rnd, p50, achieved, late_p99, pending=None, writers=4):
        return {
            "config": config,
            "rate": rate,
            "round": rnd,
            "partitions": 4,
            "producer": {
                "clicks": 12,
                "measured_clicks": 10,
                "offered_rate": rate,
                "achieved_rate": achieved,
                "late_us": {"0.99": late_p99},
                "start_us": 1_000_000,
                "seconds": 10.0,
                "warmup_s": 2.0,
            },
            "job": {
                "latency_ms": {"0.5": p50, "0.99": 2 * p50, "0.999": 3 * p50},
                "writers": writers,
                "clicks": 12,
                "measured_clicks": 10,
                "negative": 0,
                "last_write_us": 11_000_000 + int(p50 * 1000),  # p50 after the last send
            },
        } | ({"pending_records": pending} if pending is not None else {})

    raw = tmp_path / "grid.jsonl"
    lines = [
        # samples at 0.5 s (none yet), 2.5 s, 9 s and 11.5 s; warm-up ends at 3 s, sending at 11 s
        run(
            "low",
            1000,
            1,
            20.0,
            1000.0,
            50,
            [[500_000, None], [2_500_000, 4], [9_000_000, 7], [11_500_000, 0]],
        ),
        run("low", 1000, 2, 30.0, 999.0, 80, [[2_000_000, 2], [10_000_000, 9]]),
        run("low", 1000, 3, 25.0, 1000.0, 60, [[3_000_000, 6], [11_000_000, 5]]),
        run("default", 1000, 1, 1000.0, 980.0, 50),  # under 99% of the offered rate
        run("default", 2000, 1, 1000.0, 2000.0, 50, writers=8),  # restarted: twice the writers
    ]
    raw.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    cfg = {"paths": {"data_dir": str(tmp_path / "d"), "results_dir": str(tmp_path / "r")}}
    out = json.loads(summarize_latency(cfg, raw, "g").read_text())
    rows = {(r["config"], r["rate"]): r for r in out["rows"]}
    low = rows[("low", 1000)]
    assert low["rounds"] == 3 and low["p50_ms"] == {"median": 25.0, "min": 20.0, "max": 30.0}
    assert low["all_rounds_kept_schedule"] and low["measured_clicks"] == 30
    assert not rows[("default", 1000)]["all_rounds_kept_schedule"]
    assert low["all_rounds_consistent"] and rows[("default", 1000)]["all_rounds_consistent"]
    assert not rows[("default", 2000)]["all_rounds_consistent"]
    assert low["last_write_after_send_s"] == {"median": 0.025, "min": 0.02, "max": 0.03}
    assert low["warmup_s"] == [2.0]
    assert low["pending_records"] == {
        "at_warmup_end": {"median": 4.0, "min": 2, "max": 6},
        "at_send_end": {"median": 7.0, "min": 5, "max": 9},
        "max": {"median": 7.0, "min": 6, "max": 9},
    }
    assert rows[("default", 1000)]["pending_records"] is None  # not sampled


def test_stream_tables_read_the_driver_lines_and_skip_smoke_parity(tmp_path):
    import json

    from gvcr.report import stream_parity_table, stream_replay_table

    d = tmp_path / "stream"
    d.mkdir()
    lines = [
        {"label": "w"},
        {"killed_task_manager_after_s": 60, "events_unread_at_kill": 500},
        {"restored_from": "file:/checkpoints/j/chk-3", "checkpoints_completed": 9},
        {
            "run": "w-a",
            "events": 1000,
            "clicks_written": 950,
            "seconds_from_job_start": 10.4,
            "events_per_s": 96.2,
            "execution_mode": "process",
        },
        {
            "run": "w-b",
            "events": 200,
            "clicks_written": 180,
            "seconds_from_job_start": 2.0,
            "events_per_s": 100.0,
            "execution_mode": "process",
        },
    ]
    (d / "replay-w.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    t = {r["run"]: r for r in stream_replay_table(tmp_path).to_dicts()}
    assert t["w-a"]["restored_from"] == "chk-3" and t["w-a"]["uncommitted_at_kill"] == "500"
    assert t["w-b"]["killed_after_s"] == "-" and t["w-b"]["events_per_s"] == 100

    def parity(label, smoke):
        return {
            "label": label,
            "at": "cut",
            "commit": "c",
            "smoke": smoke,
            "dirty": False,
            "expected": 5,
            "stored": 5,
            "missing": 0,
            "extra": 0,
            "differ": 0,
            "duplicated": 0,
            "equal": True,
        }

    (d / "parity-cut-full.json").write_text(json.dumps(parity("full", False)))
    (d / "parity-cut-smoke.json").write_text(json.dumps(parity("smoke", True)))
    assert stream_parity_table(tmp_path)["run"].to_list() == ["full"]


def test_flink_backlog_counts_the_clicks_between_the_vertices():
    from gvcr.stream_data import flink_backlog

    def sample(t_s, sent, read, src_busy, keyed_busy, pool):
        return {
            "t_us": int(t_s * 1e6),
            "vertices": [
                {
                    "name": "Source: events -> FlatMap",
                    "read_records": sent + 10,
                    "write_records": sent,
                    "busy_ratio_mean": src_busy,
                    "backpressured_ratio_mean": 0.0,
                    "outPoolUsage_max": pool,
                },
                {
                    "name": "KEYED PROCESS",
                    "read_records": read,
                    "write_records": 0,
                    "busy_ratio_mean": keyed_busy,
                    "backpressured_ratio_mean": 0.0,
                },
            ],
        }

    samples = [
        sample(1, 100, 90, 0.1, 0.5, 0.2),  # warm-up
        sample(3, 300, 200, 0.2, 0.8, 0.9),
        sample(5, 500, 300, 0.4, 1.0, 0.6),
        sample(7, 600, 600, 0.0, 0.3, 0.0),  # after the last send
    ]
    out = flink_backlog(samples, warmup_end_us=2e6, send_end_us=6e6)
    assert out["in_flight_at_send_end"] == 200 and out["in_flight_max"] == 200
    assert out["samples_measured"] == 2
    assert abs(out["source_busy"] - 0.3) < 1e-9 and abs(out["keyed_busy"] - 0.9) < 1e-9
    assert out["source_out_pool_max"] == 0.9 and out["source_backpressured"] == 0.0
