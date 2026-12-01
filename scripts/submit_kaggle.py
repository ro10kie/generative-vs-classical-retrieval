"""Send a late submission to Kaggle (at most 5 per day) and log it as held-out use.

    uv run python scripts/submit_kaggle.py --file data/submissions/X.csv --message "..." \
        --allow-heldout [--smoke]
    uv run python scripts/submit_kaggle.py --scores

Same as the submission cells of notebooks/m1_06_heldout.ipynb. Logic: gvcr.submission.
"""

import argparse

from gvcr.config import load_config
from gvcr.submission import kaggle_scores, submit_to_kaggle

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/m1.toml")
parser.add_argument("--file")
parser.add_argument("--message")
parser.add_argument("--allow-heldout", action="store_true")
parser.add_argument("--scores", action="store_true", help="show recent submissions and scores")
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

cfg = load_config(args.config, smoke=args.smoke)
if args.scores:
    print(kaggle_scores(cfg))
else:
    submit_to_kaggle(cfg, args.file, args.message, allow_heldout=args.allow_heldout)
