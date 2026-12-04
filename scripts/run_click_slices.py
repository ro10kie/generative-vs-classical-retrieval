"""Click-protocol recall of validation two-tower models by kind of target: the click just before
it, an earlier click of the session, or a new item (docs/design.md, section 4.6). Runs on the
local CPU, a few minutes per model.

    uv run python scripts/run_click_slices.py              # the frozen configuration, every seed
    uv run python scripts/run_click_slices.py --variant mixed --seeds 0 --checkpoint <file>.pt
    uv run python scripts/run_click_slices.py --set two_tower.reject_session_targets=false

The second form scores one model stored under another name (an ablation run's checkpoint); the
third, every seed of the configuration frozen on 2026-12-02, which kept a session's own targets
among its in-batch negatives (docs/design.md, 6.1-d and 6.1-f).

The checkpoints are trained on Modal (scripts/run_two_tower.py) and copied here first; the script
prints the commands for any that are missing. Same as notebook m1_05. Logic:
gvcr.tower_launch.run_click_slices, gvcr.runs.run_click_slices_valid, gvcr.click_slices.
"""

import argparse
import json
from pathlib import Path

from gvcr.config import parse_overrides
from gvcr.tower_launch import VARIANTS, run_click_slices

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/m1.toml")
parser.add_argument("--variant", choices=list(VARIANTS), default="final")
parser.add_argument("--seeds", type=int, nargs="+")
parser.add_argument("--checkpoint", type=Path)
parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
args = parser.parse_args()
if args.checkpoint is not None and len(args.seeds or []) != 1:
    parser.error("--checkpoint is one model: name its seed with --seeds")

try:
    paths = run_click_slices(
        args.config,
        variant=args.variant,
        seeds=args.seeds,
        checkpoint=args.checkpoint,
        extra=parse_overrides(args.set),
    )
except (FileNotFoundError, ValueError) as e:
    raise SystemExit(str(e)) from None
for path in paths:
    out = json.loads(path.read_text())
    print(json.dumps({"seed": out["seed"], **out["slices"]["by_kind"]}, indent=1))
    print(f"-> {path}")
