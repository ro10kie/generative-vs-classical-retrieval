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
