"""Popularity and co-visitation + rules: validation scores or a Kaggle submission file.

    uv run python scripts/run_covisit.py valid  [--dev] [--no-pad] [--smoke]
    uv run python scripts/run_covisit.py kaggle [--no-pad] [--smoke]

Same as notebooks/m1_02 (valid) and m1_06 (kaggle). Logic: gvcr.runs. Sending a submission is
scripts/submit_kaggle.py.
"""

import argparse

from gvcr.config import load_config
from gvcr.runs import make_covisit_submission, run_covisit_valid

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=["valid", "kaggle"])
parser.add_argument("--config", default="configs/m1.toml")
parser.add_argument("--dev", action="store_true", help="10%% development subsample, not reported")
parser.add_argument("--no-pad", action="store_true", help="no popularity padding, as the notebook")
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

overrides = {"rules": {"pad": False}} if args.no_pad else None
cfg = load_config(args.config, smoke=args.smoke, overrides=overrides)
if args.mode == "valid":
    for rung, r in run_covisit_valid(cfg, dev=args.dev).items():
        print(rung, r["metrics"])
else:
    make_covisit_submission(cfg)
