"""Parsing wrk2 output (gvcr.loadtest)."""

import pytest

from gvcr.loadtest import parse_wrk2

# The layout wrk2 --latency prints (abridged).
WRK2 = """Running 1m test @ http://localhost:8080/recommend
  2 threads and 64 connections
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
