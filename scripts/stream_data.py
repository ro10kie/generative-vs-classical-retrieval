"""Offline side of the streaming path (docs/design.md, 6.5).

    uv run python scripts/stream_data.py replay            # data/stream/replay-{before_cut,from_cut}.parquet
                                                           # and results/m1/stream/replay.json (sizes)
    uv run python scripts/stream_data.py expected --at cut # data/stream/expected-cut.parquet: the
    uv run python scripts/stream_data.py expected --at end # windows the store must hold (6.5-g)
    uv run python scripts/stream_data.py expected --at week1   # and replay-week1.parquet, for the
                                                           # recovery test
    uv run python scripts/stream_data.py compare --at cut --label <run>   # a store dump against
                                                           # them: results/m1/stream/parity-*.json
    uv run python scripts/stream_data.py latency --raw data/stream/latency/<grid>.jsonl --label <grid>
                                                           # results/m1/stream/latency-<grid>.json
    ... --smoke                                            # the 1% sample, under data/smoke

The replay into Kafka and the Flink job live in streaming/ (their own environment).
Logic: gvcr.stream_data.
"""

import argparse
from pathlib import Path

from gvcr.config import load_config
from gvcr.stream_data import (
    prepare_replay,
    summarize_latency,
    write_expected_windows,
    write_parity,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("task", choices=["replay", "expected", "compare", "latency"])
parser.add_argument(
    "--at", choices=["cut", "end", "week1"], default="end", help="for expected, compare"
)
parser.add_argument("--label", help="compare: the run whose store dump; latency: the grid")
parser.add_argument("--raw", type=Path, help="latency: the grid's JSON lines")
parser.add_argument("--config", default="configs/m1.toml")
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

cfg = load_config(args.config, smoke=args.smoke)
if args.task == "replay":
    print(prepare_replay(cfg))
elif args.task == "expected":
    print(write_expected_windows(cfg, args.at))
elif args.task == "compare":
    print(write_parity(cfg, args.at, args.label))
else:
    print(summarize_latency(cfg, args.raw, args.label))
