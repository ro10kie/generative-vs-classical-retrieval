"""Convert and check the split files of milestone 2's category, then count cases and item text.

    uv run python scripts/m2_prepare.py [--config configs/m2.toml] [--smoke] [--force]
    uv run python scripts/m2_prepare.py --config configs/m2_home_and_kitchen.toml --modal

Needs scripts/m2_download.py first (the smoke stand-in needs the real processed tables). Writes
<data_dir>/processed/<category>/ and <results_dir>/dataset/<category>.json. Same as
notebooks/m2_01_data_and_cases.ipynb. Logic: gvcr.m2.prepare.
--modal: in a Modal CPU container with the memory the laptop lacks, which downloads the pinned
files itself and writes the tables to the volume (docs/design.md, 8.9-a); the record is written
here and every read of the test period for counts is logged here (gvcr.m2.launch).
"""

import argparse
import json

from gvcr.config import load_config
from gvcr.m2.launch import prepare_remote
from gvcr.m2.prepare import prepare

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/m2.toml")
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--force", action="store_true", help="convert again even if converted")
parser.add_argument("--modal", action="store_true", help="on a Modal CPU container (8.9-a)")
args = parser.parse_args()

if args.modal:
    record = prepare_remote(args.config)["record"]
else:
    record = prepare(load_config(args.config, smoke=args.smoke), force=args.force)
print(
    json.dumps(
        {
            k: record[k]
            for k in (
                "case_counts",
                "specgr_comparison",
                "history_check",
                "item_order",
                "item_text",
            )
        },
        indent=1,
    )
)
