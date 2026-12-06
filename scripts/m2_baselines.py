"""Popularity and co-visitation of milestone 2 (docs/design.md, 8.4): validation or test period.

    uv run python scripts/m2_baselines.py valid popularity [--grid] [--slices] [--smoke]
    uv run python scripts/m2_baselines.py valid covisit [--grid [STAGE]] [--slices] [--smoke]
    uv run python scripts/m2_baselines.py test popularity --allow-heldout   # once, frozen config

--grid scores every configuration of the rung's grid in configs/m2.toml ([popularity] days_grid;
one stage of [covisit_grid], by default the first) on validation, one result file each, and
prints them by validation NDCG@10. Without --grid, the configuration as written is scored.
The test period is evaluated only for the configuration frozen in configs/m2.toml, once
(docs/design.md, 8.3-i). Same as notebooks/m2_02_popularity_and_covisitation.ipynb.
Logic: gvcr.m2.runs.
"""

import argparse
import json

import polars as pl

from gvcr.config import load_config
from gvcr.m2.runs import run_baseline_grid, run_baseline_test, run_baseline_valid

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("period", choices=["valid", "test"])
parser.add_argument("rung", choices=["popularity", "covisit"])
parser.add_argument("--config", default="configs/m2.toml")
parser.add_argument("--grid", nargs="?", const="", default=None, help="valid: a grid (stage)")
parser.add_argument("--slices", action="store_true", help="valid: add the error analysis (8.3-e)")
parser.add_argument("--allow-heldout", action="store_true", help="test: read the test period")
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

cfg = load_config(args.config, smoke=args.smoke)
if args.period == "test":
    out = run_baseline_test(cfg, args.rung, allow_heldout=args.allow_heldout)
    print(json.dumps(out["metrics"], indent=1))
elif args.grid is not None:
    pl.Config.set_tbl_rows(100)
    print(run_baseline_grid(args.config, args.rung, args.grid or None, smoke=args.smoke))
else:
    record = json.loads(run_baseline_valid(cfg, args.rung, slices=args.slices).read_text())
    print(record["config_hash"], json.dumps(record["metrics"]["all"]))
