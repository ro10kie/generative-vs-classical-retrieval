"""Event-to-feature latency histogram (docs/design.md, 6.5-f).

Log-spaced buckets, 16 per doubling: bucket 0 holds values under 1 us (a clock that went
backwards lands there too and is counted apart); bucket k >= 1 holds [2^((k-1)/16), 2^(k/16)) us,
up to about 12 days. A percentile is reported as its bucket's upper edge, so it is at most
2^(1/16) - 1 = 4.4% above the true value and never below it.
"""

from __future__ import annotations

import math

PER_DOUBLING = 16
BUCKETS = PER_DOUBLING * 40 + 1


def bucket(us: float) -> int:
    if us < 1:
        return 0
    return min(int(math.log2(us) * PER_DOUBLING) + 1, BUCKETS - 1)


def upper_edge(k: int) -> float:
    return 2.0 ** (k / PER_DOUBLING)


class Histogram:
    def __init__(self, counts: list[int] | None = None, negative: int = 0):
        self.counts = list(counts) if counts is not None else [0] * BUCKETS
        self.negative = negative  # values below 0: the clocks of sender and writer disagree

    def add(self, us: float) -> None:
        self.counts[bucket(us)] += 1
        if us < 0:
            self.negative += 1

    def merge(self, other: Histogram) -> None:
        self.counts = [a + b for a, b in zip(self.counts, other.counts, strict=True)]
        self.negative += other.negative

    @property
    def n(self) -> int:
        return sum(self.counts)

    def percentile(self, q: float) -> float | None:
        """The q-quantile (0 < q <= 1) in microseconds, as an upper bucket edge."""
        if not 0 < q <= 1:
            raise ValueError(f"quantile {q} outside (0, 1]")
        n = self.n
        if n == 0:
            return None
        rank = math.ceil(q * n)
        seen = 0
        for k, c in enumerate(self.counts):
            seen += c
            if seen >= rank:
                return upper_edge(k)
        raise AssertionError("unreachable")
