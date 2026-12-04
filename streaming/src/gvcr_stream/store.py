"""Read the online store back: every session's window, for the parity check against the offline
windows (docs/design.md, 6.5-g), and a run's latency statistics (6.5-f).

    python -m gvcr_stream.store dump --out /data/stream/stored-smoke.parquet
    python -m gvcr_stream.store stats --run smoke-1
"""

from __future__ import annotations

import argparse
import json

import pyarrow as pa
import pyarrow.parquet as pq
import valkey

from gvcr_stream.latency import Histogram
from gvcr_stream.window import decode

SCHEMA = pa.schema(
    [
        ("session", pa.int32()),
        ("count", pa.int32()),
        ("last_ts", pa.int64()),
        ("aids", pa.list_(pa.int32())),
    ]
)


def dump(client: valkey.Valkey, out: str, chunk: int = 10_000) -> int:
    """Write every `s:<session>` window to a Parquet file with the columns of
    gvcr.stream_data.offline_windows; returns the number of sessions."""
    rows = {name: [] for name in SCHEMA.names}
    keys = []

    def flush_keys():
        for key, value in zip(keys, client.mget(keys), strict=True):
            if value is None:  # deleted between the scan and the read
                continue
            w = decode(value)
            rows["session"].append(int(key[2:]))
            rows["count"].append(w.count)
            rows["last_ts"].append(w.last_ts)
            rows["aids"].append(list(w.aids))
        keys.clear()

    for key in client.scan_iter(match="s:*", count=chunk):
        keys.append(key)
        if len(keys) >= chunk:
            flush_keys()
    flush_keys()
    pq.write_table(pa.table(rows, schema=SCHEMA), out)
    return len(rows["session"])


def run_stats(client: valkey.Valkey, run: str) -> dict:
    """Merge the subtasks' statistics of one run."""
    hist, subtasks, clicks = Histogram(), 0, 0
    first, last = [], []
    for key in client.scan_iter(match=f"stats:{run}:*"):
        h = client.hgetall(key)
        hist.merge(Histogram(json.loads(h[b"hist"]), int(h[b"negative"])))
        clicks += int(h[b"clicks"])
        first.append(int(h[b"first_write_us"]))
        last.append(int(h[b"last_write_us"]))
        subtasks += 1
    if not subtasks:
        raise ValueError(f"no statistics for run {run}")
    return {
        "run": run,
        "subtasks": subtasks,
        "clicks": clicks,
        "first_write_us": min(first),
        "last_write_us": max(last),
        "latency_ms": {q: hist.percentile(q) / 1000 for q in (0.5, 0.99, 0.999)}
        | {"max_bucket_edge": hist.percentile(1.0) / 1000},
        "negative": hist.negative,
        "histogram": hist.counts,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["dump", "stats"])
    parser.add_argument("--out")
    parser.add_argument("--run")
    parser.add_argument("--host", default="valkey")
    parser.add_argument("--port", type=int, default=6379)
    args = parser.parse_args(argv)
    client = valkey.Valkey(host=args.host, port=args.port)
    if args.task == "dump":
        print(json.dumps({"sessions": dump(client, args.out), "out": args.out}))
    else:
        out = run_stats(client, args.run)
        out.pop("histogram")
        print(json.dumps(out))


if __name__ == "__main__":
    main()
