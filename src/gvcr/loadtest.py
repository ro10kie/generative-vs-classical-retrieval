"""Load test of the C++ online path (serving/; docs/design.md, 6.4): the request file it replays,
and the parsing of wrk2's raw output into a result file.

The test itself runs serving/loadtest/run.sh on the load-test machine; it keeps wrk2's raw output
per rate and the machine description, which `summarize` turns into
results/m1/serving/loadtest-<label>.json.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from gvcr.paths import Paths
from gvcr.provenance import provenance, write_result
from gvcr.runs import tower_sequences

UNITS_MS = {"us": 1e-3, "ms": 1.0, "s": 1e3, "m": 6e4}
PERCENTILES = ("50.000", "75.000", "90.000", "99.000", "99.900", "99.990", "100.000")


def make_requests(cfg: dict) -> Path:
    """Request bodies {"clicks": [aid, ...]} for a seeded sample of validation sessions, as far
    as they are visible (the sessions the recommender serves), last `window` clicks, one per
    line."""
    sc = cfg["serving"]
    seq = tower_sequences(cfg, "valid_visible")
    n = min(int(sc["request_sessions"]), len(seq))
    rows = np.random.default_rng(int(sc["parity_seed"])).choice(len(seq), n, replace=False)
    path = Paths.from_config(cfg).data / "serving" / "requests.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for i in rows:
            clicks = seq.items[i, : seq.lengths[i]].astype(np.int64) - 1
            f.write(json.dumps({"clicks": clicks.tolist()}) + "\n")
    return path


def _ms(value: str, unit: str) -> float:
    return float(value) * UNITS_MS[unit]


def parse_wrk2(text: str) -> dict:
    """Latency percentiles (ms, from the HdrHistogram of recorded latency, which wrk2 corrects
    for coordinated omission), achieved throughput and errors from one wrk2 --latency run."""
    out: dict = {"latency_ms": {}}
    section = text.split("Latency Distribution (HdrHistogram - Recorded Latency)", 1)
    if len(section) != 2:
        raise ValueError("no recorded-latency distribution in wrk2 output")
    for pct in PERCENTILES:
        m = re.search(rf"^\s*{re.escape(pct)}%\s+([\d.]+)(us|ms|s|m)\s*$", section[1], re.MULTILINE)
        if m is None:
            raise ValueError(f"no {pct}% line in wrk2 output")
        out["latency_ms"][f"p{pct.rstrip('0').rstrip('.')}"] = _ms(*m.groups())
    out["requests_per_s"] = float(re.search(r"Requests/sec:\s+([\d.]+)", text).group(1))
    out["requests"] = int(re.search(r"(\d+) requests in", text).group(1))
    non2xx = re.search(r"Non-2xx or 3xx responses:\s+(\d+)", text)
    out["non_2xx"] = int(non2xx.group(1)) if non2xx else 0
    sock = re.search(r"Socket errors: connect (\d+), read (\d+), write (\d+), timeout (\d+)", text)
    out["socket_errors"] = sum(int(g) for g in sock.groups()) if sock else 0
    return out


def summarize(cfg: dict, raw_dir: Path, label: str) -> Path:
    """Result file from a run.sh output folder: one entry per offered rate."""
    rates = {}
    for f in sorted(raw_dir.glob("rate-*.txt"), key=lambda f: int(f.stem.split("-")[1])):
        rates[f.stem.split("-")[1]] = parse_wrk2(f.read_text())
    machine = (raw_dir / "machine.txt").read_text()
    model = re.search(r"^Model name:\s+(.+)$", machine, re.MULTILINE)
    result = {
        "experiment": "serving_loadtest",
        "label": label,
        "cpu": model.group(1).strip() if model else None,
        "machine": machine,
        "serve_log": (raw_dir / "serve.log").read_text(),
        "by_offered_rate": rates,
        **provenance(cfg, seed=None),
    }
    return write_result(
        Paths.from_config(cfg).results / "serving" / f"loadtest-{label}.json", result
    )
