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
from pathlib import Path

from gvcr.config import load_config
from gvcr.m2.harness import load_dataset
from gvcr.m2.heldout import log_count_read
from gvcr.m2.prepare import history_lengths
from gvcr.provenance import git_state, provenance, write_result

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/m2.toml")
parser.add_argument("--caps", type=int, nargs="+", default=[20, 50])
args = parser.parse_args()

cfg = load_config(args.config)
cfg["_git"] = git_state()
ds = load_dataset(cfg, allow_heldout=True)
lengths = history_lengths(ds, tuple(args.caps))
log_count_read(cfg, f"history lengths and what caps {args.caps} cut (8.3-b, 8.9-b)")
category = cfg["data"]["category"]
record = {"experiment": "m2_history_lengths", "category": category, "periods": lengths,
          **provenance(cfg, seed=None)}  # fmt: skip
path = Path(cfg["paths"]["results_dir"]) / "dataset" / f"{category}-history-lengths.json"
write_result(path, record)
print(json.dumps(lengths, indent=1))
