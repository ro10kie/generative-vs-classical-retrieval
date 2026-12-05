"""Load test of the C++ online path (serving/; docs/design.md, 6.4): the request files it replays,
and the parsing of a run's raw output into a result file.

The test itself runs serving/loadtest/run.sh (or campaign.sh, which repeats it for several
builds) on the load-test machine; it keeps wrk2's raw output per rate, the kernel's TCP counters
around each rate, the build and the machine description, which `summarize` turns into
results/m1/serving/loadtest-<label>.json.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import polars as pl

from gvcr.data import TYPE_CODES
from gvcr.paths import Paths
from gvcr.provenance import provenance, write_result
from gvcr.runs import _sequence_events, tower_sequences

UNITS_MS = {"us": 1e-3, "ms": 1.0, "s": 1e3, "m": 6e4}
PERCENTILES = ("50.000", "75.000", "90.000", "99.000", "99.900", "99.990", "100.000")
WEIGHTINGS = ("click", "session")
# Kernel TCP counters kept per rate (differences over the rate's run). The first two count
# connection attempts the listen queue had no room for; their retries come about a second later.
TCP_COUNTERS = (
    "TcpExt.ListenOverflows",
    "TcpExt.ListenDrops",
    "TcpExt.TCPSynRetrans",
    "TcpExt.TCPReqQFullDoCookies",
    "Tcp.ActiveOpens",
    "Tcp.RetransSegs",
)


def click_requests(
    events: pl.DataFrame | pl.LazyFrame, window: int, n: int, seed: int
) -> list[np.ndarray]:
    """Requests as live traffic sends them: one after every click, carrying the session's clicks
    up to and including it (the last `window`), for `n` clicks drawn uniformly from all clicks,
    in random order. A session with more clicks sends more requests, and its later requests
    carry more context."""
    clicks = (
        events.lazy()
        .filter(pl.col("type") == TYPE_CODES["clicks"])
        .sort("session", "pos")
        .select("session", "aid")
        .collect()
    )
    aids = clicks["aid"].to_numpy().astype(np.int64)
    session = clicks["session"].to_numpy()
    first = np.ones(len(session), dtype=bool)
    first[1:] = session[1:] != session[:-1]
    start = np.maximum.accumulate(np.where(first, np.arange(len(session)), 0))  # session's 1st row
    rows = np.random.default_rng(seed).choice(len(aids), min(n, len(aids)), replace=False)
    return [aids[max(start[i], i - window + 1) : i + 1] for i in rows]


def session_requests(cfg: dict, n: int, seed: int) -> list[np.ndarray]:
    """One request per sampled validation session at the point where its visible part ends (the
    competition's cut), carrying its last `window` clicks."""
    seq = tower_sequences(cfg, "valid_visible")
    rows = np.random.default_rng(seed).choice(len(seq), min(n, len(seq)), replace=False)
    return [seq.items[i, : seq.lengths[i]].astype(np.int64) - 1 for i in rows]


def make_requests(cfg: dict, weighting: str = "click") -> Path:
    """Request bodies {"clicks": [aid, ...]}, one per line, from the validation week:
    data/serving/requests-<weighting>.jsonl. `click` (one request per click, as live traffic) is
    the main load-test workload; `session` (one per session) the comparison
    (docs/design.md, 6.4-f)."""
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}")
    sc = cfg["serving"]
    n, seed = int(sc["requests"]), int(sc["request_seed"])
    if weighting == "click":
        window = int(cfg["two_tower"]["window"])
        requests = click_requests(_sequence_events(cfg, "valid_eval"), window, n, seed)
    else:
        requests = session_requests(cfg, n, seed)
    path = Paths.from_config(cfg).data / "serving" / f"requests-{weighting}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for clicks in requests:
            f.write(json.dumps({"clicks": clicks.tolist()}) + "\n")
    return path


def store_requests(cfg: dict) -> dict[str, Path]:
    """Two request files for the timing of the store read (docs/design.md, 6.5-h), over the same
    sessions in the same order: `requests-store-clicks.jsonl` carries each session's window after
    the full replay ({"clicks": [...]}), `requests-store-session.jsonl` only its id
    ({"session": id}), so the service reads that same window from the store. The GRU and the
    search do the same work for both; the difference is the read. Sessions are drawn as the click
    workload draws them: one per click of the validation week, uniformly (serving.requests and
    serving.request_seed)."""
    from gvcr.stream_data import CLICK, replay_path, stream_dir

    sc = cfg["serving"]
    n, seed = int(sc["requests"]), int(sc["request_seed"])
    clicks = (
        pl.scan_parquet(replay_path(cfg, "from_cut"))
        .filter(pl.col("type") == CLICK)
        .select("session")
        .collect()["session"]
        .to_numpy()
    )
    rows = np.random.default_rng(seed).choice(len(clicks), min(n, len(clicks)), replace=False)
    drawn = pl.DataFrame({"session": clicks[rows]}).with_row_index("i")
    windows = pl.read_parquet(stream_dir(cfg) / "expected-end.parquet", columns=["session", "aids"])
    joined = drawn.join(windows, on="session", how="left").sort("i")
    if joined["aids"].null_count():
        raise ValueError("a drawn session has no window after the full replay")
    out = Paths.from_config(cfg).data / "serving"
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "clicks": out / "requests-store-clicks.jsonl",
        "session": out / "requests-store-session.jsonl",
    }
    with paths["clicks"].open("w") as fc, paths["session"].open("w") as fs:
        for session, aids in joined.select("session", "aids").iter_rows():
            fc.write(json.dumps({"clicks": aids}) + "\n")
            fs.write(json.dumps({"session": session}) + "\n")
    return paths


def store_read_stats(before: dict, after: dict) -> dict:
    """The store reads between two /stats answers of the service: counts and the time per read
    (percentiles as upper edges of buckets of 16 per doubling from 1 us)."""
    counts = np.array(after["store_read_us_histogram"]) - np.array(
        before["store_read_us_histogram"]
    )
    n = int(counts.sum())

    def percentile(q: float) -> float | None:
        if n == 0:
            return None
        k = int(np.searchsorted(np.cumsum(counts), int(np.ceil(q * n))))
        return 2.0 ** (k / 16)

    return {
        "batches": after["store_batches"] - before["store_batches"],
        "keys": after["store_keys"] - before["store_keys"],
        "failures": after["store_failures"] - before["store_failures"],
        "read_us": {"p50": percentile(0.5), "p99": percentile(0.99), "max": percentile(1.0)},
    }


def _ms(value: str, unit: str) -> float:
    return float(value) * UNITS_MS[unit]


def parse_wrk2(text: str) -> dict:
    """Latency percentiles (ms, from the HdrHistogram of recorded latency, which wrk2 corrects
    for coordinated omission), achieved throughput, errors and each thread's calibration mean
    from one wrk2 --latency run."""
    out: dict = {"latency_ms": {}}
    section = text.split("Latency Distribution (HdrHistogram - Recorded Latency)", 1)
    if len(section) != 2:
        raise ValueError("no recorded-latency distribution in wrk2 output")
    for pct in PERCENTILES:
        m = re.search(rf"^\s*{re.escape(pct)}%\s+([\d.]+)(us|ms|s|m)\s*$", section[1], re.MULTILINE)
        if m is None:
            raise ValueError(f"no {pct}% line in wrk2 output")
        out["latency_ms"][f"p{pct.rstrip('0').rstrip('.')}"] = _ms(*m.groups())
    # Each wrk2 thread's mean latency over its first 10 s. Threads 1.5 or more times apart mean
    # one of them started out of step with its schedule (docs/design.md, 6.4-g).
    out["calibration_mean_ms"] = [
        _ms(*m) for m in re.findall(r"Thread calibration: mean lat\.: ([\d.]+)(us|ms|s|m),", text)
    ]
    out["requests_per_s"] = float(re.search(r"Requests/sec:\s+([\d.]+)", text).group(1))
    out["requests"] = int(re.search(r"(\d+) requests in", text).group(1))
    non2xx = re.search(r"Non-2xx or 3xx responses:\s+(\d+)", text)
    out["non_2xx"] = int(non2xx.group(1)) if non2xx else 0
    sock = re.search(r"Socket errors: connect (\d+), read (\d+), write (\d+), timeout (\d+)", text)
    out["socket_errors"] = sum(int(g) for g in sock.groups()) if sock else 0
    return out


def parse_proc_net(text: str) -> dict[str, int]:
    """Counters from /proc/net/netstat and /proc/net/snmp: each section is a line of names and a
    line of values with the same prefix ("TcpExt: ListenOverflows ..."). Keys are
    "<prefix>.<name>"."""
    lines = [line.split() for line in text.splitlines() if line.strip()]
    out: dict[str, int] = {}
    i = 0
    while i + 1 < len(lines):
        names, values = lines[i], lines[i + 1]
        if (
            names[0] == values[0]
            and len(names) == len(values)
            and not names[1].lstrip("-").isdigit()
        ):
            prefix = names[0].rstrip(":")
            out.update({f"{prefix}.{k}": int(v) for k, v in zip(names[1:], values[1:])})
            i += 2
        else:
            i += 1
    return out


def tcp_deltas(before: str, after: str) -> dict[str, int]:
    b, a = parse_proc_net(before), parse_proc_net(after)
    return {k: a[k] - b[k] for k in TCP_COUNTERS}


def parse_fields(text: str) -> dict[str, str]:
    """`key: value` lines (build.txt, the head of machine.txt)."""
    return {
        k.strip(): v.strip()
        for k, v in (line.split(":", 1) for line in text.splitlines() if ":" in line)
    }


def summarize(cfg: dict, raw_dir: Path, label: str, subdir: str = "serving") -> Path:
    """Result file from a run.sh output folder: one entry per offered rate, with the kernel's
    TCP counters over that rate; the build the server came from (commit, -march=native or not,
    compiler) and the run's inputs (SHA-256 of serve, the model's manifest and index, and the
    request file). The git state recorded under `summarized_by` is that of the parsing code."""
    rates = {}
    for f in sorted(raw_dir.glob("rate-*.txt"), key=lambda f: int(f.stem.split("-")[1])):
        rate = f.stem.split("-")[1]
        rates[rate] = parse_wrk2(f.read_text())
        before, after = raw_dir / f"tcp-{rate}-before.txt", raw_dir / f"tcp-{rate}-after.txt"
        rates[rate]["offered_per_s"] = float(rate)
        rates[rate]["tcp"] = tcp_deltas(before.read_text(), after.read_text())
        s_before, s_after = (
            raw_dir / f"stats-{rate}-before.json",
            raw_dir / f"stats-{rate}-after.json",
        )
        if s_before.exists() and s_after.exists():
            rates[rate]["store"] = store_read_stats(
                json.loads(s_before.read_text()), json.loads(s_after.read_text())
            )
    if not rates:
        raise ValueError(f"no rate-*.txt in {raw_dir}")
    machine = (raw_dir / "machine.txt").read_text()
    build = parse_fields((raw_dir / "build.txt").read_text())
    if build.get("commit", "unknown") == "unknown":
        raise ValueError("build.txt names no commit: build the image with --build-arg GIT_COMMIT")
    head = parse_fields(machine.split("Architecture:", 1)[0])
    model = re.search(r"^Model name:\s+(.+)$", machine, re.MULTILINE)
    result = {
        "experiment": "serving_loadtest",
        "label": label,
        "build": build,  # the server's code: the commit the image was built from
        "run": head,  # date, hashes of serve, the model and the requests, serve and wrk2 options
        "cpu": model.group(1).strip() if model else None,
        "machine": machine,
        "serve_log": (raw_dir / "serve.log").read_text(),
        "by_offered_rate": rates,
        "summarized_by": provenance(cfg, seed=None),  # the code that parsed the raw output
    }
    return write_result(Paths.from_config(cfg).results / subdir / f"loadtest-{label}.json", result)
