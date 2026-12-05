"""Parsing wrk2 output (gvcr.loadtest)."""

import pytest

from gvcr.loadtest import parse_wrk2

# The layout wrk2 --latency prints (abridged).
WRK2 = """Running 1m test @ http://localhost:8080/recommend
  2 threads and 64 connections
  Thread calibration: mean lat.: 5.736ms, rate sampling interval: 18ms
  Thread calibration: mean lat.: 812.00us, rate sampling interval: 10ms
  Thread Stats   Avg      Stdev     Max   +/- Stdev
    Latency   812.34us  401.22us   9.87ms   88.12%
  Latency Distribution (HdrHistogram - Recorded Latency)
 50.000%  750.00us
 75.000%    0.98ms
 90.000%    1.23ms
 99.000%    2.50ms
 99.900%    5.10ms
 99.990%    8.00ms
 99.999%    9.80ms
100.000%    1.20s

  Detailed Percentile spectrum:
       Value   Percentile   TotalCount 1/(1-Percentile)
       0.123     0.000000            1         1.00
  119987 requests in 1.00m, 31.45MB read
  Socket errors: connect 0, read 1, write 0, timeout 2
  Non-2xx or 3xx responses: 4
Requests/sec:   1999.78
Transfer/sec:    536.75KB
"""


def test_parse_wrk2_reads_percentiles_in_ms_throughput_and_errors():
    out = parse_wrk2(WRK2)
    lat = out["latency_ms"]
    assert lat["p50"] == pytest.approx(0.75) and lat["p99"] == pytest.approx(2.5)
    assert lat["p99.9"] == pytest.approx(5.1) and lat["p100"] == pytest.approx(1200.0)
    assert out["requests_per_s"] == pytest.approx(1999.78) and out["requests"] == 119987
    assert out["non_2xx"] == 4 and out["socket_errors"] == 3
    assert out["calibration_mean_ms"] == pytest.approx([5.736, 0.812])


def test_parse_wrk2_refuses_output_without_the_latency_distribution():
    with pytest.raises(ValueError):
        parse_wrk2("Requests/sec: 10\n")


def test_click_requests_send_one_request_per_click_with_the_clicks_so_far():
    import polars as pl

    from gvcr.loadtest import click_requests

    # Session 1 clicks 10, 11, 12 with a cart in between (not a click); session 2 clicks 20 once.
    # Rows are out of order: the session's position decides the order of its clicks.
    events = pl.DataFrame(
        {
            "session": [1, 2, 1, 1, 1],
            "pos": [2, 0, 0, 3, 1],
            "aid": [11, 20, 10, 12, 99],
            "type": [0, 0, 0, 0, 1],
        }
    )
    got = click_requests(events, window=2, n=10, seed=0)
    assert sorted(tuple(r.tolist()) for r in got) == [(10,), (10, 11), (11, 12), (20,)]
    # A sample smaller than the click count draws clicks, not sessions: same set, fewer of it.
    some = click_requests(events, window=2, n=2, seed=1)
    assert len(some) == 2 and {tuple(r.tolist()) for r in some} <= {
        (10,),
        (10, 11),
        (11, 12),
        (20,),
    }


NETSTAT_BEFORE = """TcpExt: SyncookiesSent ListenOverflows ListenDrops TCPSynRetrans TCPReqQFullDoCookies
TcpExt: 1 5 5 3 1
IpExt: InNoRoutes InOctets
IpExt: 0 100
Ip: Forwarding DefaultTTL
Ip: 1 64
Tcp: RtoAlgorithm MaxConn ActiveOpens RetransSegs
Tcp: 1 -1 10 2
"""
NETSTAT_AFTER = NETSTAT_BEFORE.replace("TcpExt: 1 5 5 3 1", "TcpExt: 1 9 9 5 1").replace(
    "Tcp: 1 -1 10 2", "Tcp: 1 -1 74 2"
)


def test_tcp_deltas_read_proc_net_sections():
    from gvcr.loadtest import parse_proc_net, tcp_deltas

    counters = parse_proc_net(NETSTAT_BEFORE)
    assert counters["TcpExt.ListenOverflows"] == 5 and counters["Tcp.MaxConn"] == -1
    assert counters["IpExt.InOctets"] == 100
    d = tcp_deltas(NETSTAT_BEFORE, NETSTAT_AFTER)
    assert d["TcpExt.ListenOverflows"] == 4 and d["TcpExt.TCPSynRetrans"] == 2
    assert d["Tcp.ActiveOpens"] == 64 and d["Tcp.RetransSegs"] == 0


def _raw_run(path, build="commit: abc1234\nnative: ON\ncompiler: c++ 13\n"):
    path.mkdir()
    (path / "rate-2000.txt").write_text(WRK2)
    (path / "tcp-2000-before.txt").write_text(NETSTAT_BEFORE)
    (path / "tcp-2000-after.txt").write_text(NETSTAT_AFTER)
    (path / "build.txt").write_text(build)
    (path / "serve.log").write_text("loaded x\n")
    (path / "machine.txt").write_text(
        "date: 2026-12-03T00:00:00Z\nrequests: requests-click.jsonl\nrequests_sha256: e130\n"
        "serve_options: --threads 64\nArchitecture: x86_64\nModel name: Some CPU\n"
    )
    return path


def test_summarize_records_the_build_requests_and_tcp_counters(tmp_path):
    from gvcr.config import load_config
    from gvcr.loadtest import summarize

    repo = __import__("pathlib").Path(__file__).resolve().parents[1]
    paths = {"data_dir": str(tmp_path / "data"), "results_dir": str(tmp_path / "results")}
    cfg = load_config(repo / "configs" / "m1.toml", overrides={"paths": paths})
    out = summarize(cfg, _raw_run(tmp_path / "run"), "x")
    r = __import__("json").loads(out.read_text())
    assert r["build"]["commit"] == "abc1234" and r["build"]["native"] == "ON"
    assert r["run"]["requests"] == "requests-click.jsonl" and r["run"]["requests_sha256"] == "e130"
    assert "commit" in r["summarized_by"] and "commit" not in r
    assert r["cpu"] == "Some CPU"
    rate = r["by_offered_rate"]["2000"]
    assert rate["offered_per_s"] == 2000 and rate["tcp"]["TcpExt.ListenOverflows"] == 4
    with pytest.raises(ValueError, match="GIT_COMMIT"):
        summarize(cfg, _raw_run(tmp_path / "nobuild", build="commit: unknown\n"), "y")


def _campaign_result(results, label, rates, requests=None, calibration=(2.0, 2.1)):
    """A minimal summarize() output: {offered rate: (achieved, p99 ms)}."""
    import json

    workload = label.split("-")[0]
    by_rate = {
        str(rate): {
            "latency_ms": {"p50": p99 / 2, "p99": p99, "p99.9": p99 * 2},
            "requests_per_s": achieved,
            "non_2xx": 0,
            "socket_errors": 0,
            "tcp": {"TcpExt.ListenOverflows": 0},
            "calibration_mean_ms": list(calibration),
        }
        for rate, (achieved, p99) in rates.items()
    }
    r = {
        "label": label,
        "build": {"commit": "abcdef0123"},
        "run": {"requests": requests or f"requests-{workload}.jsonl"},
        "by_offered_rate": by_rate,
    }
    (results / "serving").mkdir(parents=True, exist_ok=True)
    (results / "serving" / f"loadtest-{label}.json").write_text(json.dumps(r))


def test_serving_target_applies_the_rules_of_the_protocol(tmp_path):
    import polars as pl

    from gvcr.report import serving_table, serving_target

    for k in (1, 2, 3):
        # baseline: sustains 4,000 (p99 8 ms) but not 6,000; within 10 ms up to 4,000
        _campaign_result(tmp_path, f"click-base-r{k}", {4000: (4000, 8 + k), 6000: (5000, 900)})
        # optimised: within 10 ms at 6,000; p99 3 ms at 4,000
        _campaign_result(tmp_path, f"click-opt-r{k}", {4000: (4000, 3), 6000: (6000, 6 + k / 10)})
        # without the row-by-row path: ranges overlap with opt at 6,000
        _campaign_result(
            tmp_path,
            f"click-opt-g1-r{k}",
            {4000: (4000, 3.5), 6000: (6000, 6.2)},
            calibration=(2.0, 5.0) if k == 1 else (2.0, 2.1),  # one thread out of step
        )
    _campaign_result(tmp_path / "other", "smoke", {4000: (4000, 1.0)})  # not a campaign label
    assert (
        serving_table(tmp_path / "other").is_empty()
        and serving_target(tmp_path / "other").is_empty()
    )
    _campaign_result(tmp_path, "smoke", {4000: (4000, 1.0)})  # ignored next to campaign runs
    table = serving_table(tmp_path)
    assert table.height == 6 and set(table["rounds"]) == {3}
    base4000 = table.filter((table["config"] == "base") & (table["offered"] == 4000))
    assert base4000["p99_ms"].item() == "10.0 (9.0-11.0)" and base4000["within_10ms"].item() == "no"
    assert table.group_by("config").agg(pl.col("lockstep_runs").sum()).sort("config").rows() == [
        ("base", 0),
        ("opt", 0),
        ("opt-g1", 2),  # round 1, at both rates
    ]

    t = {r["check"]: r for r in serving_target(tmp_path).to_dicts()}
    target = t["target"]
    # base's highest rate within 10 ms in every round: none (round 2 and 3 are above 10 ms at
    # 4,000); opt's: 6,000. p99 compared at base's highest sustained rate, 4,000: 3 / 10.
    assert target["capacity_10ms_a"] == 0 and target["capacity_10ms_b"] == 6000
    assert target["p99_rate"] == 4000 and target["p99_ratio"] == 0.3 and target["met"]
    row = t["row-by-row path"]
    assert row["p99_rate"] == 6000 and not row["met"]  # 6.1-6.3 against 6.2: ranges overlap


def test_serving_runs_refuse_a_label_that_contradicts_the_request_file(tmp_path):
    from gvcr.report import serving_runs

    _campaign_result(
        tmp_path, "click-base-r1", {4000: (4000, 3)}, requests="requests-session.jsonl"
    )
    with pytest.raises(ValueError, match="label says click"):
        serving_runs(tmp_path)


def test_store_read_stats_take_the_difference_between_two_answers():
    from gvcr.loadtest import store_read_stats

    hist = [0] * 641
    before = {"store_batches": 2, "store_keys": 10, "store_failures": 0}
    before["store_read_us_histogram"] = list(hist)
    hist[16 * 7 + 1] += 3  # reads of about 128-133 us
    hist[16 * 10 + 1] += 1  # one of about 1 ms
    after = {"store_batches": 6, "store_keys": 30, "store_failures": 1}
    after["store_read_us_histogram"] = hist
    r = store_read_stats(before, after)
    assert (r["batches"], r["keys"], r["failures"]) == (4, 20, 1)
    assert r["read_us"]["p50"] == 2 ** ((16 * 7 + 1) / 16)
    assert r["read_us"]["max"] == 2 ** ((16 * 10 + 1) / 16)
