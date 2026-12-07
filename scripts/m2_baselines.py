"""Popularity and co-visitation of milestone 2 (docs/design.md, 8.4): validation or test period.

    uv run python scripts/m2_baselines.py valid popularity [--grid] [--slices] [--smoke]
    uv run python scripts/m2_baselines.py valid covisit [--grid [STAGE]] [--slices] [--smoke]
    uv run python scripts/m2_baselines.py test popularity --allow-heldout   # once, frozen config
    uv run python scripts/m2_baselines.py valid text_neighbours --slices    # the untrained reference

--grid scores every configuration of the rung's grid in configs/m2.toml ([popularity] days_grid;
one stage of [covisit_grid], named when there are several) on validation, one result file each, and
prints them by validation NDCG@10. Without --grid, the configuration as written is scored.
The test period is evaluated only for the configuration frozen in configs/m2.toml, once
(docs/design.md, 8.3-i). text_neighbours is no rung of the ladder but a reference with nothing
fitted (8.10): the items nearest in frozen text vectors to the last history item; it is scored on
validation only and refused on the test period. --modal: validation ranked on a Modal GPU, for a category whose
catalogue is too large for the laptop (8.9-a); with --grid, each configuration on the fixed tenth
of the validation cases (8.9-e). Same as
notebooks/m2_02_popularity_and_covisitation.ipynb.
Logic: gvcr.m2.runs.
"""

import argparse
import json

import polars as pl

from gvcr.config import load_config
from gvcr.m2.launch import baseline_grid_remote, baseline_remote
from gvcr.m2.runs import run_baseline_grid, run_baseline_test, run_baseline_valid

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("period", choices=["valid", "test"])
parser.add_argument("rung", choices=["popularity", "covisit", "text_neighbours"])
parser.add_argument("--config", default="configs/m2.toml")
parser.add_argument("--grid", nargs="?", const="", default=None, help="valid: a grid (stage)")
parser.add_argument("--slices", action="store_true", help="valid: add the error analysis (8.3-e)")
parser.add_argument("--allow-heldout", action="store_true", help="test: read the test period")
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--modal", action="store_true", help="valid: ranked on a Modal GPU (8.9-a)")
args = parser.parse_args()

cfg = load_config(args.config, smoke=args.smoke)
if args.period == "test":
    out = run_baseline_test(cfg, args.rung, allow_heldout=args.allow_heldout)
    print(json.dumps(out["metrics"], indent=1))
elif args.grid is not None:
    pl.Config.set_tbl_rows(100)
    if args.modal:  # on the fixed tenth of the validation cases (8.9-e)
        print(baseline_grid_remote(args.config, args.rung, args.grid or None))
    else:
        print(run_baseline_grid(args.config, args.rung, args.grid or None, smoke=args.smoke))
else:
    if args.modal:
        path = baseline_remote(args.config, args.rung, slices=args.slices)
    else:
        path = run_baseline_valid(cfg, args.rung, slices=args.slices)
    record = json.loads(path.read_text())
    print(record["config_hash"], json.dumps(record["metrics"]["all"]))
