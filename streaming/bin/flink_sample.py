"""One sample of a running job's backpressure, as one JSON line (bin/latency_grid.sh with
FLINK_SAMPLES=1; docs/design.md, 6.5-f). Standard library only: it runs on the host, against the
web UI published on 127.0.0.1:8081.

    python3 bin/flink_sample.py <job id>

Per job vertex: the records it has read and written (`read-records`, `write-records`); from the
backpressure endpoint, the level and the mean over subtasks of the share of time each was
backpressured, busy and idle; and the mean and largest input and output buffer-pool usage over
subtasks. The web UI refreshes metrics every 10 s (`metrics.fetcher.update-interval`), so a
sample can be that old; the counters of one sample come from the same refresh.
"""

import json
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8081"
POOLS = ("inPoolUsage", "outPoolUsage")


def get(path: str):
    with urllib.request.urlopen(BASE + path, timeout=5) as r:
        return json.load(r)


def mean(values):
    return sum(values) / len(values) if values else None


def vertex(jid: str, v: dict) -> dict:
    out = {
        "name": v["name"],
        "read_records": v["metrics"]["read-records"],
        "write_records": v["metrics"]["write-records"],
    }
    bp = get(f"/jobs/{jid}/vertices/{v['id']}/backpressure")
    subtasks = bp.get("subtasks", [])
    out["backpressure_level"] = bp.get("backpressureLevel")
    for key, name in (("ratio", "backpressured"), ("busyRatio", "busy"), ("idleRatio", "idle")):
        out[f"{name}_ratio_mean"] = mean([s[key] for s in subtasks if key in s])
    names = [
        m["id"]
        for m in get(f"/jobs/{jid}/vertices/{v['id']}/subtasks/metrics")
        if m["id"].endswith(POOLS) and "." not in m["id"].split("Buffers.")[-1]
    ]
    if names:
        got = get(
            f"/jobs/{jid}/vertices/{v['id']}/subtasks/metrics?agg=avg,max&get=" + ",".join(names)
        )
        for m in got:
            pool = next(p for p in POOLS if m["id"].endswith(p))
            out[f"{pool}_mean"], out[f"{pool}_max"] = m["avg"], m["max"]
    return out


def main(jid: str) -> None:
    t_us = time.time_ns() // 1000
    job = get(f"/jobs/{jid}")
    print(json.dumps({"t_us": t_us, "vertices": [vertex(jid, v) for v in job["vertices"]]}))


if __name__ == "__main__":
    main(sys.argv[1])
