"""Draw the figures for the README, docs/results.md and the blog posts from the result files.

    uv run python scripts/make_figures.py [--grid grid-1]     # M1, from results/m1/
    uv run python scripts/make_figures.py --milestone m2      # M2 checkpoint 4, results/m2/

m1: the stream's latency against the delay study (logic: gvcr.figures). m2: from the timing
campaign's newest pair of records, cases a second by batch size and the cost of a million
requests (logic: gvcr.m2.figures). Writes docs/figures/.
"""

import argparse
import json
from pathlib import Path

from gvcr.config import load_config
from gvcr.figures import stream_latency_vs_delay
from gvcr.paths import Paths
from gvcr.report import m1_tables

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--grid", default="grid-1", help="the latency grid's label")
parser.add_argument("--config", default="configs/m1.toml")
parser.add_argument("--milestone", default="m1", choices=["m1", "m2"])
args = parser.parse_args()

if args.milestone == "m2":
    from gvcr.m2.figures import cost_per_million, throughput_by_batch
    from gvcr.m2.report import campaign_records

    pair = campaign_records(Path("results/m2"))
    if not pair:
        raise SystemExit("no record of the timing campaign in results/m2/latency/")
    print(throughput_by_batch(pair[0], Path("docs/figures/m2-decoding-throughput.png")))
    print(cost_per_million(pair, Path("docs/figures/m2-cost-per-million.png")))
    raise SystemExit(0)

cfg = load_config(args.config)
latency = json.loads(
    (Paths.from_config(cfg).results / "stream" / f"latency-{args.grid}.json").read_text()
)
if latency.get("dirty") or latency.get("smoke"):
    raise SystemExit(f"latency-{args.grid}.json is from a dirty tree or a smoke run")
delay = m1_tables(cfg)["m1-delay"]
print(stream_latency_vs_delay(latency["rows"], delay, Path("docs/figures/m1-stream-latency.png")))
