"""Popularity and co-visitation of milestone 2 (docs/design.md, 8.4): validation or test period.

    uv run python scripts/m2_baselines.py valid popularity [--grid] [--slices] [--smoke]
    uv run python scripts/m2_baselines.py valid covisit [--grid] [--slices] [--smoke]
    uv run python scripts/m2_baselines.py test popularity --allow-heldout   # once, frozen config

--grid scores every configuration of the rung's grid in configs/m2.toml ([popularity] days_grid,
[covisit_grid]) on validation, one result file each, and prints them by validation NDCG@10.
The test period is evaluated only for the configuration frozen in configs/m2.toml, once
(docs/design.md, 8.3-i). Same as notebooks/m2_02_popularity_and_covisitation.ipynb.
Logic: gvcr.m2.runs.
"""

import argparse
import json

from gvcr.config import load_config
from gvcr.m2.runs import grid_overrides, run_baseline_test, run_baseline_valid

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("period", choices=["valid", "test"])
parser.add_argument("rung", choices=["popularity", "covisit"])
parser.add_argument("--config", default="configs/m2.toml")
parser.add_argument("--grid", action="store_true", help="valid: every configuration of the grid")
parser.add_argument("--slices", action="store_true", help="valid: add the error analysis (8.3-e)")
parser.add_argument("--allow-heldout", action="store_true", help="test: read the test period")
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

if args.period == "test":
    cfg = load_config(args.config, smoke=args.smoke)
    out = run_baseline_test(cfg, args.rung, allow_heldout=args.allow_heldout)
    print(json.dumps(out["metrics"], indent=1))
else:
    base = load_config(args.config, smoke=args.smoke)
    variants = grid_overrides(base, args.rung) if args.grid else [{}]
    rows = []
    for overrides in variants:
        cfg = load_config(args.config, smoke=args.smoke, overrides=overrides or None)
        record = json.loads(run_baseline_valid(cfg, args.rung, slices=args.slices).read_text())
        rows.append((record["metrics"]["all"][cfg["eval"]["select"]], overrides, record))
    for value, overrides, record in sorted(rows, key=lambda r: -r[0]):
        m = record["metrics"]["all"]
        print(
            f"{cfg['eval']['select']} {value:.4f}  recall@50 {m['recall@50']:.4f}  "
            f"{record['config_hash']}  {json.dumps(overrides)}"
        )
