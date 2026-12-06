"""Download the pinned Amazon Reviews 2023 files of one category (docs/design.md, 8.2).

    uv run python scripts/m2_download.py [--config configs/m2.toml] [--category Video_Games]
    uv run python scripts/m2_download.py --model sentence-t5-base   # the text encoder (8.8-a)

Writes <data_dir>/hf/<repository path> and checks each file's size and SHA-256 against the pinned
revision. Logic: gvcr.m2.download.
"""

import argparse
import json
from pathlib import Path

from gvcr.config import load_config
from gvcr.m2.download import download_category, download_model

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/m2.toml")
parser.add_argument("--category", default=None, help="default: [data] category of the config")
parser.add_argument("--model", default=None, help="a pinned model instead of a category's data")
args = parser.parse_args()

cfg = load_config(args.config)
data_dir = Path(cfg["paths"]["data_dir"])
if args.model:
    print(json.dumps(download_model(data_dir, args.model), indent=2))
else:
    category = args.category or cfg["data"]["category"]
    print(json.dumps(download_category(data_dir, category), indent=2))
