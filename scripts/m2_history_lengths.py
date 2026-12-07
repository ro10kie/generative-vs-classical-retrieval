"""How long the cases' whole histories are, and what a history cap of each size cuts, per period
(docs/design.md, 8.3-b and 8.9-b): counts from positions, with no prediction. The test period is
read for counts (8.3-i, step 1), and the read is logged.

    uv run python scripts/m2_history_lengths.py --config configs/m2_home_and_kitchen.toml

Needs the category's processed tables under <data_dir>/processed/<category>/ (for a category
prepared on Modal, copy interactions.parquet and items.parquet from the volume with
`uv run modal volume get gvcr-data /m2/processed/<category>/<file> <data_dir>/processed/<category>/`).
Writes <results_dir>/dataset/<category>-history-lengths.json. Logic: gvcr.m2.prepare.
"""

import argparse
import json

from gvcr.config import load_config
from gvcr.m2.prepare import count_history_lengths
from gvcr.provenance import git_state

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/m2.toml")
parser.add_argument("--caps", type=int, nargs="+", default=[20, 50])
args = parser.parse_args()

cfg = load_config(args.config)
cfg["_git"] = git_state()
print(json.dumps(count_history_lengths(cfg, tuple(args.caps)), indent=1))
