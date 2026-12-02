"""HNSW index over a validation two-tower model's item vectors, against exact search
(docs/design.md, section 6.3). Runs on the local CPU.

    uv run python scripts/run_ann.py                 # the frozen configuration's seed-0 model
    uv run python scripts/run_ann.py --checkpoint data/checkpoints/<file>.pt

The checkpoint is trained on Modal (scripts/run_two_tower.py) and copied here first; the script
prints the command if it is missing. Logic: gvcr.runs.run_ann_valid, gvcr.ann.
"""

import argparse
import json
from pathlib import Path

from gvcr.config import load_config, parse_overrides
from gvcr.modal_app import VOLUME
from gvcr.paths import Paths
from gvcr.provenance import write_result
from gvcr.runs import run_ann_valid, tower_checkpoint_name

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/m1.toml")
parser.add_argument("--checkpoint", type=Path)
parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
args = parser.parse_args()

cfg = load_config(args.config, overrides=parse_overrides(args.set))
name = tower_checkpoint_name(cfg, int(cfg["ann"]["model_seed"]))
ckpt = args.checkpoint or Paths.from_config(cfg).data / "checkpoints" / name
if not ckpt.exists():
    raise SystemExit(
        f"{ckpt} is missing; copy it from the volume first:\n"
        f"    uv run modal volume get {VOLUME} /checkpoints/{name} {ckpt}"
    )
out = run_ann_valid(cfg, ckpt)
path = Paths.from_config(cfg).results / "valid" / f"ann-{out['config_hash']}.json"
write_result(path, out)
print(json.dumps({"exact": out["exact"], "by_ef_search": out["by_ef_search"]}, indent=1))
print(f"-> {path}")
