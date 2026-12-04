import json

import pyarrow.parquet as pq
import pytest

from gvcr_stream.latency import Histogram
from gvcr_stream.replay import event_value
from gvcr_stream.store import dump, run_stats
from gvcr_stream.window import Window, encode, store_key


class Client:
    """A stand-in for valkey.Valkey whose SCAN returns some keys twice, as SCAN may."""

    def __init__(self, kv, hashes=None):
        self.kv, self.hashes = kv, hashes or {}

    def scan_iter(self, match, count=None):
        prefix = match.rstrip("*").encode()
        keys = [k for k in list(self.kv) + list(self.hashes) if k.startswith(prefix)]
        yield from keys
        yield from keys[:2]  # duplicates

    def mget(self, keys):
        return [self.kv.get(k) for k in keys]

    def hgetall(self, key):
        return self.hashes[key]


def test_dump_writes_each_session_once(tmp_path):
    windows = {7: Window(2, 200, (10, 11)), 12_899_778: Window(60, 5, tuple(range(51)))}
    client = Client({store_key(s): encode(w) for s, w in windows.items()})
    out = tmp_path / "stored.parquet"
    assert dump(client, str(out), chunk=1) == 2
    rows = pq.read_table(out).to_pylist()
    assert sorted(r["session"] for r in rows) == [7, 12_899_778]
    r = next(r for r in rows if r["session"] == 7)
    assert (r["count"], r["last_ts"], r["aids"]) == (2, 200, [10, 11])


def test_run_stats_merges_writers():
    def stats(values, clicks, first, last):
        h = Histogram()
        for v in values:
            h.add(v)
        return {
            b"hist": json.dumps(h.counts).encode(),
            b"negative": b"0",
            b"clicks": str(clicks).encode(),
            b"first_write_us": str(first).encode(),
            b"last_write_us": str(last).encode(),
        }

    client = Client(
        {},
        {
            b"stats:r:a": stats([1_000, 2_000], 2, 100, 500),
            b"stats:r:b": stats([4_000], 1, 50, 900),
            b"stats:other:a": stats([9], 1, 0, 0),
        },
    )
    out = run_stats(client, "r")
    assert (out["writers"], out["clicks"]) == (2, 3)
    assert (out["first_write_us"], out["last_write_us"]) == (50, 900)
    assert 4.0 <= out["latency_ms"]["max_bucket_edge"] <= 4.0 * 2 ** (1 / 16)
    with pytest.raises(ValueError):
        run_stats(client, "missing")


def test_event_value_is_compact_json():
    v = event_value(1, 2, 3, 0, 4)
    assert v == b'{"session":1,"aid":2,"ts":3,"type":0,"sent_us":4}'


def test_warm_up_events_carry_a_flag():
    assert json.loads(event_value(1, 2, 3, 0, 4, warm_up=True))["w"] == 1
    assert "w" not in json.loads(event_value(1, 2, 3, 0, 4))
