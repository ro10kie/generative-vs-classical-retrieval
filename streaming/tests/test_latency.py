import math

import pytest

from gvcr_stream.latency import BUCKETS, PER_DOUBLING, Histogram, bucket, upper_edge


def test_buckets_cover_their_values():
    for us in (1, 1.5, 7, 1_000, 123_456.7, 3.6e9):
        k = bucket(us)
        assert upper_edge(k - 1) <= us < upper_edge(k)
    assert bucket(0.5) == bucket(-3) == 0
    assert bucket(1e30) == BUCKETS - 1


def test_percentiles_are_upper_edges_within_the_bucket_width():
    h = Histogram()
    values = [100 * i for i in range(1, 1001)]  # 100 us .. 100 ms
    for v in values:
        h.add(v)
    for q, true in ((0.5, 50_000), (0.99, 99_000), (1.0, 100_000)):
        p = h.percentile(q)
        assert true <= p <= true * 2 ** (1 / PER_DOUBLING) * (1 + 1e-12)
    assert h.n == 1000


def test_merge_and_negative_values():
    a, b = Histogram(), Histogram()
    a.add(5)
    b.add(-2)
    b.add(5)
    a.merge(b)
    assert a.n == 3 and a.negative == 1
    assert a.percentile(1 / 3) == upper_edge(0)
    assert Histogram().percentile(0.5) is None


def test_percentile_rank_is_the_ceiling():
    h = Histogram()
    for v in (10, 20, 30, 40):
        h.add(v)
    assert h.percentile(0.5) == upper_edge(bucket(20))
    assert h.percentile(0.51) == upper_edge(bucket(30))
    assert math.isclose(h.percentile(0.25), upper_edge(bucket(10)))


@pytest.mark.parametrize("q", [0.0, -0.1, 1.5])
def test_quantiles_outside_the_unit_interval_are_refused(q):
    h = Histogram()
    h.add(10)
    with pytest.raises(ValueError):
        h.percentile(q)
