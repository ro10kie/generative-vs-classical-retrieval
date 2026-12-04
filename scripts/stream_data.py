"""Offline side of the streaming path (docs/design.md, 6.5).

    uv run python scripts/stream_data.py replay            # data/stream/replay-{before_cut,from_cut}.parquet
                                                           # and results/m1/stream/replay.json (sizes)
    uv run python scripts/stream_data.py expected --at cut # data/stream/expected-cut.parquet: the
    uv run python scripts/stream_data.py expected --at end # windows the store must hold (6.5-g)
    uv run python scripts/stream_data.py compare --at cut --label <run>   # a store dump against
                                                           # them: results/m1/stream/parity-*.json
    ... --smoke                                            # the 1% sample, under data/smoke

The replay into Kafka and the Flink job live in streaming/ (their own environment).
Logic: gvcr.stream_data.
"""

import argparse

from gvcr.config import load_config
from gvcr.stream_data import prepare_replay, write_expected_windows, write_parity

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("task", choices=["replay", "expected", "compare"])
parser.add_argument("--at", choices=["cut", "end"], default="end", help="for expected, compare")
parser.add_argument("--label", help="for compare: the run whose store dump is compared")
parser.add_argument("--config", default="configs/m1.toml")
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

cfg = load_config(args.config, smoke=args.smoke)
if args.task == "replay":
    print(prepare_replay(cfg))
elif args.task == "expected":
    print(write_expected_windows(cfg, args.at))
else:
    print(write_parity(cfg, args.at, args.label))
