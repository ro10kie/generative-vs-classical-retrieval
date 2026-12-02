"""HNSW index over a validation two-tower model's item vectors, against exact search
(docs/design.md, section 6.3). Runs on the local CPU.

    uv run python scripts/run_ann.py                 # the frozen configuration's seed-0 model
    uv run python scripts/run_ann.py --checkpoint data/checkpoints/<file>.pt

The checkpoint is trained on Modal (scripts/run_two_tower.py) and copied here first; the script
prints the command if it is missing. Same as notebook m1_05. Logic: gvcr.tower_launch.run_ann,
gvcr.runs.run_ann_valid, gvcr.ann.
"""

import argparse
import json
from pathlib import Path

from gvcr.tower_launch import run_ann

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/m1.toml")
parser.add_argument("--checkpoint", type=Path)
args = parser.parse_args()

try:
    path = run_ann(args.config, checkpoint=args.checkpoint)
except FileNotFoundError as e:
    raise SystemExit(str(e)) from None
out = json.loads(path.read_text())
print(json.dumps({"exact": out["exact"], "by_ef_search": out["by_ef_search"]}, indent=1))
print(f"-> {path}")
