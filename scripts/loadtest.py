"""Load test of the C++ online path: build the request file, and turn a run's raw wrk2 output
into a result file (docs/design.md, 6.4).

    uv run python scripts/loadtest.py requests [--weighting click|session]
                                            # data/serving/requests-<weighting>.jsonl
    uv run python scripts/loadtest.py summarize <raw dir> <label>   # results/m1/serving/...
    uv run python scripts/loadtest.py store-requests     # data/serving/requests-store-{clicks,
                                                         # session}.jsonl (docs/design.md, 6.5-h)
    uv run python scripts/loadtest.py summarize <raw dir> <label> --subdir stream   # the store
                                                         # read timing: results/m1/stream/...

The run itself: serving/loadtest/run.sh inside the serving image on the load-test machine
(steps in serving/README.md). Logic: gvcr.loadtest.
"""

import argparse
from pathlib import Path

from gvcr.config import load_config
from gvcr.loadtest import WEIGHTINGS, make_requests, store_requests, summarize

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("task", choices=["requests", "store-requests", "summarize"])
parser.add_argument("raw_dir", nargs="?", type=Path)
parser.add_argument("label", nargs="?")
parser.add_argument("--weighting", choices=WEIGHTINGS, default="click")
parser.add_argument("--subdir", default="serving", help="summarize: results/m1/<subdir>/")
parser.add_argument("--config", default="configs/m1.toml")
args = parser.parse_args()

cfg = load_config(args.config)
if args.task == "requests":
    print(make_requests(cfg, args.weighting))
elif args.task == "store-requests":
    print(store_requests(cfg))
else:
    print(summarize(cfg, args.raw_dir, args.label, args.subdir))
