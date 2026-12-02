"""Export the frozen two-tower model, its HNSW index and the parity fixture for the C++ service.

    uv run python scripts/export_serving.py            # -> data/serving/<checkpoint>/

Needs the served checkpoint in data/checkpoints/ (copied from the Modal volume; the error says
how). Logic: gvcr.serving_export.
"""

import argparse

from gvcr.config import load_config, parse_overrides
from gvcr.serving_export import export_serving

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/m1.toml")
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
args = parser.parse_args()

print(
    export_serving(load_config(args.config, smoke=args.smoke, overrides=parse_overrides(args.set)))
)
