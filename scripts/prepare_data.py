"""Convert the downloaded OTTO files to Parquet and build the validation split.

    uv run python scripts/prepare_data.py [--config configs/m1.toml] [--smoke]

Same as notebooks/m1_01_data_and_split.ipynb. Logic: gvcr.prepare.prepare_data.
"""

import argparse
import json

from gvcr.config import load_config
from gvcr.prepare import prepare_data

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/m1.toml")
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

print(json.dumps(prepare_data(load_config(args.config, smoke=args.smoke)), indent=2))
